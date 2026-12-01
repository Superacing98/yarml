"""Dataset to learn which strings of a sample a yarGen rule should use, and to
compare a learned choice with yarGen's own (yarml.train_string_ranker).

For every TRAIN file of an experiment the candidate strings are the ones a simple
yarGen rule can use (see yarml.string_ceiling): strings of yarGen's extraction
that are in fewer than 10 train files and not in the goodware databases. For
every candidate the script records:

    count       train files that contain it (what yarGen knows when it ranks)
    held_out    1 if it is in the held-out sibling: another train file of the same
                family, set aside for this file (the next one in the family)
    count_wo    count without the held-out sibling
    siblings    other train files of the family that contain it
    in_yargen   1 if yarGen put it in the simple rule of the file (--rules)
    test        TEST files of the family that contain it, scanned with YARA with
                the string written as yarGen writes it (evaluation only)

A model trained to predict `held_out` from the string and `count_wo` sees what
yarGen sees (strings and counts of the known samples) and learns to predict an
unseen sample. That matches how the rules are used. The strings of yarGen's real rules are
scanned on the same test files, so both choices are measured the same way.

    python -m yarml.build_string_ranking --corpus C:\\corpus --split C:\\results\\run8\\split.json --rules C:\\results\\run8\\baseline.yar --out C:\\string_ranking

Output (in --out):
  strings.tsv.gz  one row per candidate string (contains malware strings: keep it on the VM)
  yargen.tsv      per train file with a simple rule: number of rule strings and, per
                  test file of its family, how many of them it contains (counts only)
  families.json   train and test file ids and names per family
  stats.json
"""

import argparse
import gzip
import json
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import yara

from . import evaluate as ev
from .build_string_dataset import load_yargen
from .string_ceiling import (CHUNK, MAX_COUNT, _file_strings, _init_worker, compile_family, load_goodware,
                             matched_strings, yara_literal)
from .validate_rules import split_rules

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HASH_DEF = re.compile(r'^\s*hash\d+\s*=\s*"([0-9a-fA-F]{64})"')
STRING_DEF = re.compile(r'^\s*\$[sx]\d+\s*=\s*("(?:[^"\\]|\\.)*")((?:\s+(?:fullword|ascii|wide|nocase))*)')


def yargen_simple_rules(path):
    """sha256 of the source sample -> string literals of its simple rule (rules with
    one hash meta), as '"text" fullword ascii'."""
    with open(path, encoding="utf-8", errors="surrogateescape") as f:
        chunks = split_rules(f.read())
    out = {}
    for name, text in chunks:
        if not name:
            continue
        hashes, lits = [], []
        for line in text.splitlines():
            m = HASH_DEF.match(line)
            if m:
                hashes.append(m.group(1).lower())
                continue
            m = STRING_DEF.match(line)
            if m:
                lits.append(" ".join([m.group(1)] + m.group(2).split()))
        if len(hashes) == 1 and lits:
            out[hashes[0]] = lits
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="String ranking dataset (run it on the analysis VM)")
    ap.add_argument("--corpus", required=True, help="Malware corpus (sub-folders = families)")
    ap.add_argument("--split", required=True, help="split.json of an experiment")
    ap.add_argument("--rules", required=True, help="baseline .yar of the same experiment (yarGen's choice)")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--dbs", default=os.path.join(ROOT, "dbs"), help="yarGen goodware DB folder (default ./dbs)")
    ap.add_argument("--yargen", default=os.path.join(ROOT, "yarGen.py"))
    ap.add_argument("--max-size", type=int, default=10, help="skip files larger than N MB (default 10, as yarGen)")
    ap.add_argument("--timeout", type=int, default=60, help="YARA timeout per file in seconds")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args(argv)

    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    with open(args.split, encoding="utf-8") as f:
        split = json.load(f)
    print("[+] Hashing corpus to find the files of %s ..." % args.split)
    files, expected = ev.find_split_files(args.corpus, split, args.max_size << 20)
    if not files:
        raise SystemExit("[E] none of the files in split.json was found under %s" % args.corpus)
    if len(files) < expected:
        print("[W] found %d of %d files (missing files are skipped)" % (len(files), expected))
    sha_of = {v[0]: sha for sha, v in files.items()}
    family = {v[0]: v[1] for v in files.values()}
    train = sorted(v[0] for v in files.values() if v[2] == "train")
    test = sorted(v[0] for v in files.values() if v[2] == "test")
    train_id = {p: i for i, p in enumerate(train)}
    test_id = {p: i for i, p in enumerate(test)}
    tests = defaultdict(list)
    for p in test:
        tests[family[p]].append(p)

    yargen_rules = yargen_simple_rules(args.rules)
    with_rule = sum(1 for p in train if sha_of[p] in yargen_rules)
    print("[+] %s: %d simple rules, %d of %d train files have one" % (args.rules, len(yargen_rules), with_rule, len(train)))
    if not with_rule:
        raise SystemExit("[E] no simple rule of --rules belongs to a train file of --split (wrong experiment?)")

    print("[+] Extracting strings from %d train files with %d processes ..." % (len(train), args.workers))
    strings = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.yargen,)) as pool:
        for i, (path, found) in enumerate(pool.map(_file_strings, train, chunksize=4), 1):
            strings[path] = found or []
            if i % 200 == 0 or i == len(train):
                print("[+]   %d/%d files (%.0fs)" % (i, len(train), time.time() - t0))
    count = Counter(s for found in strings.values() for s in found)
    good, db_files = load_goodware(args.dbs, count, t0)

    yg = load_yargen(args.yargen)
    by_family = defaultdict(list)
    for p in train:
        by_family[family[p]].append(p)
    st = Counter()
    pool_sizes = []
    out_rows = gzip.open(os.path.join(args.out, "strings.tsv.gz"), "wt", encoding="utf-8",
                         errors="surrogateescape", newline="\n")
    out_rows.write("family\ttrain_id\tcount\tcount_wo\theld_out\tsiblings\tin_yargen\ttest\tstring\n")
    out_y = open(os.path.join(args.out, "yargen.tsv"), "w", encoding="utf-8", newline="\n")
    out_y.write("family\ttrain_id\trule_strings\tin_pool\ttest_found\n")
    for n_fam, fam in enumerate(sorted(by_family), 1):
        members = by_family[fam]
        sets = [set(strings[p]) for p in members]
        pools, cands = {}, {}
        for i, p in enumerate(members):
            lit_of = {}
            for s in strings[p]:
                if count[s] < MAX_COUNT and s not in good:
                    lit = yara_literal(yg, s)
                    if lit:
                        lit_of[s] = lit
            cands[i] = lit_of
            pools[(i, "p")] = list(lit_of.values())
            if sha_of[p] in yargen_rules:
                pools[(i, "y")] = yargen_rules[sha_of[p]]
        rules, removed, final = compile_family(pools)
        st["rejected_by_yara"] += removed

        # scan the test files: which pool strings and how many yarGen strings each one contains
        lit_tests = defaultdict(list)    # (i, literal) -> [test ids]
        y_found = defaultdict(dict)      # i -> {test id: rule strings found}
        for t in tests.get(fam, []):
            try:
                matches = rules.match(t, timeout=args.timeout, fast=True) if rules is not None else []
            except yara.Error:
                st["scan_errors"] += 1
                continue
            for (i, kind, chunk), ids in matched_strings(matches).items():
                if kind == "y":
                    y_found[i][test_id[t]] = y_found[i].get(test_id[t], 0) + len(ids)
                else:
                    lits = final[(i, "p")]
                    for j in ids:
                        lit_tests[(i, lits[chunk * CHUNK + j])].append(test_id[t])

        for i, p in enumerate(members):
            held = (i + 1) % len(members) if len(members) > 1 else None
            kept = set(final.get((i, "p"), []))
            in_rule = set(final.get((i, "y"), []))
            pool_sizes.append(len(kept))
            for s, lit in cands[i].items():
                if lit not in kept:
                    continue
                h = int(held is not None and s in sets[held])
                sib = sum(1 for k in range(len(members)) if k != i and s in sets[k])
                tl = lit_tests.get((i, lit), [])
                out_rows.write("%s\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t%s\n" % (
                    fam, train_id[p], count[s], count[s] - h, h, sib, int(lit in in_rule),
                    ";".join(map(str, tl)), s))
                st["rows"] += 1
                st["held_out_positive"] += h
                st["rows_with_test_hit"] += bool(tl)
            if (i, "y") in final:
                rule_lits = final[(i, "y")]
                n_in_pool = sum(1 for lit in rule_lits if lit in kept)
                st["rule_strings"] += len(rule_lits)
                st["rule_strings_in_pool"] += n_in_pool
                found = y_found.get(i, {})
                out_y.write("%s\t%d\t%d\t%d\t%s\n" % (fam, train_id[p], len(rule_lits), n_in_pool, ";".join(
                    "%d:%d" % (tid, found.get(tid, 0)) for tid in sorted(test_id[t] for t in tests.get(fam, [])))))
        if n_fam % 20 == 0 or n_fam == len(by_family):
            print("[+]   %d/%d families, %d rows (%.0fs)" % (n_fam, len(by_family), st["rows"], time.time() - t0))
    out_rows.close()
    out_y.close()

    families = {fam: {"train": [{"id": train_id[p], "file": os.path.basename(p), "rule": sha_of[p] in yargen_rules}
                                for p in by_family[fam]],
                      "test": [{"id": test_id[t], "file": os.path.basename(t)} for t in tests.get(fam, [])]}
                for fam in sorted(by_family)}
    with open(os.path.join(args.out, "families.json"), "w", encoding="utf-8") as f:
        json.dump(families, f, indent=1)
    stats = {
        "split": os.path.abspath(args.split), "rules": os.path.abspath(args.rules), "dbs": db_files,
        "train_files": len(train), "test_files": len(test), "families": len(by_family),
        "train_files_with_simple_rule": with_rule,
        "pool_size": {"median": statistics.median(pool_sizes) if pool_sizes else 0,
                      "mean": round(statistics.mean(pool_sizes), 1) if pool_sizes else 0},
        "rule_strings_in_pool_pct": round(100.0 * st["rule_strings_in_pool"] / max(st["rule_strings"], 1), 1),
        "held_out_positive_pct": round(100.0 * st["held_out_positive"] / max(st["rows"], 1), 2),
        "counts": dict(st), "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("[=] %d candidate strings, %.2f%% in the held-out sibling, %.1f%% of yarGen's rule strings are candidates" % (
        st["rows"], stats["held_out_positive_pct"], stats["rule_strings_in_pool_pct"]))
    print("[+] Done in %.0fs -> %s" % (time.time() - t0, args.out))


if __name__ == "__main__":
    sys.exit(main())
