"""How many test files could any choice of strings detect? This is the ceiling for
a better string scorer (ML or DL).

yarGen builds a rule from each training sample with up to 20 of its strings. The
rule fires on a file that contains enough of them ("8 of them", "4 of them") or
one highly specific "$x" string. A better string scorer can only change WHICH
strings are chosen. So a better choice can detect a test file only if a train
file of its family has enough usable strings that the test file also contains.
For every test file and every train file of its family this script counts:

    pool    strings of the train file (yarGen's extract_strings) that are in
            fewer than 10 train files (the ones yarGen can put in a simple
            rule) and not in the yarGen goodware databases
    common  the same, but in 10 or more train files (only super rules use them)

The test files are scanned with YARA, with the strings written the way yarGen
writes them (ascii / wide, fullword unless cut at 128 chars or hex-like). So
"shared" means "a yarGen rule string would match".

    python -m yarml.string_ceiling --corpus C:\\corpus --split C:\\results\\run7\\split.json --out C:\\string_ceiling

Output (in --out):
  stats.json      share of test files with >= k shared strings (k = 1, 2, 4, 8)
  test_files.tsv  per test file: path, family, size, best counts and, for every
                  train file of the family, "name:pool:common" (counts only)
Run it where the malware is (the analysis VM). The output contains no strings
and no code, only counts and file names.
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIDE = "UTF16LE:"
THRESHOLDS = (1, 2, 4, 8)
MAX_COUNT = 10        # yarGen leaves strings in >= 10 samples out of simple rules
MAX_LEN = 128         # yarGen -s
CHUNK = 5000          # strings per YARA rule (YARA's default limit is 10000)
LINE_RE = re.compile(r"line (\d+)")

_yg = None


def _init_worker(yargen_path):
    global _yg
    _yg = load_yargen(yargen_path)


def _file_strings(path):
    try:
        with open(path, "rb") as f:
            data = f.read()
        return path, sorted(set(_yg.extract_strings(data)))
    except Exception:
        return path, None


def yara_literal(yg, s):
    """The rule string yarGen writes for s (see generate_rules): '"..." fullword ascii'."""
    enc = "ascii"
    if s.startswith(WIDE):
        s, enc = s[len(WIDE):], "wide"
    fullword = not yg.is_hex_encoded(s, check_length=False)
    if len(s) >= MAX_LEN:
        s = s[:MAX_LEN].rstrip("\\")
        fullword = False
        if not s:
            return None
    return '"%s"%s %s' % (yg.escape_control_chars(s), " fullword" if fullword else "", enc)


def compile_family(pools):
    """pools: {(train index, kind): [literals]} -> (rules named r<idx>_<kind><chunk>,
    literals removed, final pools). Duplicate literals are merged and a literal that
    YARA rejects is removed; string $s<j> of chunk c is final_pools[key][c * CHUNK + j]."""
    pools = {k: list(dict.fromkeys(v)) for k, v in pools.items() if v}
    removed = 0
    for _ in range(1000):
        lines, where = [], {}
        for (idx, kind), lits in sorted(pools.items()):
            for c in range(0, len(lits), CHUNK):
                lines.append("rule r%d_%s%d {" % (idx, kind, c // CHUNK))
                lines.append("  strings:")
                for j, lit in enumerate(lits[c:c + CHUNK]):
                    where[len(lines) + 1] = ((idx, kind), c + j)
                    lines.append("    $s%d = %s" % (j, lit))
                lines.append("  condition:")
                lines.append("    any of them")
                lines.append("}")
        if not lines:
            return None, removed, pools
        try:
            return yara.compile(source="\n".join(lines)), removed, pools
        except yara.SyntaxError as e:
            m = LINE_RE.search(str(e))
            if not m or int(m.group(1)) not in where:
                raise
            key, pos = where[int(m.group(1))]
            del pools[key][pos]
            removed += 1
    raise RuntimeError("too many strings rejected by YARA")


def shared_counts(rules, path, timeout):
    """-> {(train index, kind): distinct strings found in path}, or None on a scan error."""
    try:
        matches = rules.match(path, timeout=timeout, fast=True)
    except yara.Error:
        return None
    out = Counter()
    for (idx, kind, _), ids in matched_strings(matches).items():
        out[(idx, kind)] += len(ids)  # chunks of one pool hold different strings
    return out


def matched_strings(matches):
    """YARA matches of compile_family rules -> {(train index, kind, chunk): {string number}}."""
    out = {}
    for m in matches:
        head, _, rest = m.rule[1:].partition("_")
        ids = {sm.identifier if hasattr(sm, "identifier") else sm[1] for sm in m.strings}
        out[(int(head), rest[0], int(rest[1:]))] = {int(i[2:]) for i in ids}
    return out


def load_goodware(dbs, candidates, t0):
    """Strings of `candidates` found in the yarGen goodware DBs. -> (set, DB file names)"""
    db_files = sorted(f for f in os.listdir(dbs) if f.startswith("good-strings") and f.endswith(".db"))
    if not db_files:
        raise SystemExit("[E] no good-strings*.db in %s" % dbs)
    good = set()
    for name in db_files:
        with gzip.open(os.path.join(dbs, name), "rb") as f:
            part = json.loads(f.read())
        if len(candidates) < len(part):
            good.update(s for s in candidates if s in part)
        else:
            good.update(s for s in part if s in candidates)
        del part
        print("[+]   %s: %d train strings found in goodware so far (%.0fs)" % (name, len(good), time.time() - t0))
    return good, db_files


def main(argv=None):
    ap = argparse.ArgumentParser(description="Ceiling of string selection (run it on the analysis VM)")
    ap.add_argument("--corpus", required=True, help="Malware corpus (sub-folders = families)")
    ap.add_argument("--split", required=True, help="split.json of an experiment")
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
    train = sorted(v[0] for v in files.values() if v[2] == "train")
    family = {v[0]: v[1] for v in files.values()}
    tests = defaultdict(list)
    for path, fam, part in files.values():
        if part == "test":
            tests[fam].append(path)

    # ---- strings of the train files (yarGen's extraction, in parallel)
    print("[+] Extracting strings from %d train files with %d processes ..." % (len(train), args.workers))
    strings = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                             initargs=(args.yargen,)) as pool:
        for i, (path, found) in enumerate(pool.map(_file_strings, train, chunksize=4), 1):
            strings[path] = found or []
            if i % 200 == 0 or i == len(train):
                print("[+]   %d/%d files (%.0fs)" % (i, len(train), time.time() - t0))
    count = Counter(s for found in strings.values() for s in found)
    print("[+] %d distinct strings" % len(count))

    # ---- goodware strings (yarGen DBs, read one part at a time)
    good, db_files = load_goodware(args.dbs, count, t0)

    # ---- per family: YARA rules from the train pools, scanned on the test files
    yg = load_yargen(args.yargen)
    by_family = defaultdict(list)
    for path in train:
        by_family[family[path]].append(path)
    pool_sizes, rejected, scan_errors = [], 0, 0
    rows, best = [], {}
    for n_fam, fam in enumerate(sorted(by_family), 1):
        members = by_family[fam]
        pools = {}
        for idx, path in enumerate(members):
            usable = [s for s in strings[path] if s not in good]
            for kind, keep in (("p", lambda s: count[s] < MAX_COUNT), ("c", lambda s: count[s] >= MAX_COUNT)):
                lits = [lit for lit in (yara_literal(yg, s) for s in usable if keep(s)) if lit]
                pools[(idx, kind)] = lits
            pool_sizes.append(len(pools[(idx, "p")]))
        rules, removed, _ = compile_family(pools)
        rejected += removed
        for t in sorted(tests.get(fam, [])):
            counts = shared_counts(rules, t, args.timeout) if rules is not None else Counter()
            if counts is None:
                scan_errors += 1
                counts = Counter()
            per = [(os.path.basename(members[i]), counts[(i, "p")], counts[(i, "c")]) for i in range(len(members))]
            per.sort(key=lambda x: (-x[1], -x[2], x[0]))
            b_pool = max((p for _, p, _ in per), default=0)
            b_all = max((p + c for _, p, c in per), default=0)
            best[t] = (b_pool, b_all)
            rows.append((t, fam, os.path.getsize(t), len(members), b_pool, b_all,
                         ";".join("%s:%d:%d" % x for x in per)))
        if n_fam % 20 == 0 or n_fam == len(by_family):
            print("[+]   %d/%d families, %d test files (%.0fs)" % (n_fam, len(by_family), len(rows), time.time() - t0))

    with open(os.path.join(args.out, "test_files.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("file\tfamily\tsize\ttrain_files\tbest_pool\tbest_all\tshared\n")
        for r in rows:
            f.write("%s\t%s\t%d\t%d\t%d\t%d\t%s\n" % r)

    n = len(best)
    pct = lambda k, i: round(100.0 * sum(1 for v in best.values() if v[i] >= k) / max(n, 1), 1)
    stats = {
        "split": os.path.abspath(args.split), "dbs": db_files,
        "train_files": len(train), "test_files": n, "families": len(by_family),
        "distinct_strings": len(count), "train_strings_in_goodware": len(good),
        "pool_size": {"median": statistics.median(pool_sizes) if pool_sizes else 0,
                      "mean": round(statistics.mean(pool_sizes), 1) if pool_sizes else 0,
                      "empty": sum(1 for x in pool_sizes if x == 0)},
        "ceiling_pool_pct": {str(k): pct(k, 0) for k in THRESHOLDS},
        "ceiling_all_pct": {str(k): pct(k, 1) for k in THRESHOLDS},
        "strings_rejected_by_yara": rejected, "scan_errors": scan_errors,
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("[=] test files sharing >= k pool strings with a train file of their family: %s" % ", ".join(
        "k=%s %.1f%%" % kv for kv in stats["ceiling_pool_pct"].items()))
    print("[=] ... counting also the strings in >= %d train files (super rules): %s" % (MAX_COUNT, ", ".join(
        "k=%s %.1f%%" % kv for kv in stats["ceiling_all_pct"].items())))
    print("[+] Done in %.0fs -> %s" % (time.time() - t0, args.out))


if __name__ == "__main__":
    sys.exit(main())
