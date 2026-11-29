"""Build the training set of the yarML opcode scorer, and measure how much a better
opcode choice could gain.

yarGen --opcodes-mode capstone keeps, for each sample, up to --opcodes-max patterns
that are not in the goodware DB (those with the smallest hash). It then puts the -n
best of them in the rule, ranked by the number of training samples that contain
them. When a rule comes from one file, that count is often 1 for every pattern,
so the choice says nothing about the other samples of the family. This script
reproduces that pool for every TRAIN file of an experiment and, for every pattern
of the pool, records:

    count      training samples whose pool contains it (what yarGen ranks by)
    siblings   other TRAIN files of the same family that contain it (the label)
    families   other families whose train files contain it (generic code)
    test       TEST files of the same family that contain it (evaluation only)

The test files are never used as a label: they only tell whether a choice of
opcodes would have matched the unseen samples, like the YARA rule would.

It also prints the ceiling: the share of test files for which some train file of
their family has at least one pool pattern in common with them (no ranking can do
better), and how often yarGen's own top-k contains one.

    python -m yarml.build_opcode_dataset --corpus C:\\corpus --split C:\\results\\run7\\split.json --out C:\\opcode_ds

Output (in --out): patterns.tsv.gz, families.json, stats.json.
Run it where the malware is (the analysis VM): the files contain malware code.
"""

import argparse
import gzip
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import build_opcode_db as odb
from . import evaluate as ev
from . import opcode_extractor as ox

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOPK = (1, 3, 5, 10)
MAX_COUNT = 10  # yarGen drops opcodes found in >= 10 samples


def _patterns(task):
    path, window, sample, max_code = task
    try:
        with open(path, "rb") as f:
            data = f.read()
        return path, ox.extract_patterns(data, window, sample, max_code)
    except Exception:
        return path, []


def find_files(corpus, split, max_size):
    """sha256 -> (path, family, "train"/"test") for the files of split.json."""
    wanted = {}
    for part in ("train", "test"):
        for sha, fam in split[part].items():
            wanted[sha.lower()] = (fam, part)
    found = {}
    for path in ev.iter_files(corpus, max_size):
        sha = ev.sha256_file(path)
        if sha in wanted and sha not in found:
            found[sha] = (path,) + wanted[sha]
    return found, len(wanted)


def yargen_rank(pool, count):
    """yarGen's rank_cap_opcodes: more samples first, then fixed bytes, then text."""
    usable = [p for p in pool if count[p] < MAX_COUNT]
    return sorted(usable, key=lambda p: (-count[p], -ox.fixed_bytes(p), p))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the opcode scorer dataset (run it on the analysis VM)")
    ap.add_argument("--corpus", required=True, help="Malware corpus (sub-folders = families)")
    ap.add_argument("--split", required=True, help="split.json of an experiment")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--opcodes-db", default=os.path.join(ROOT, "dbs", "good-capopcodes.npz"))
    ap.add_argument("--opcodes-max", type=int, default=1000, help="pool size per file, as yarGen (default 1000)")
    ap.add_argument("--max-size", type=int, default=20, help="skip files larger than N MB (default 20)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args(argv)

    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    db_hashes, db_counts, meta = odb.load_db(args.opcodes_db)
    window, sample, max_code = meta["window"], meta["sample"], meta["max_code"]
    with open(args.split, encoding="utf-8") as f:
        split = json.load(f)

    print("[+] Hashing corpus to find the files of %s ..." % args.split)
    files, expected = find_files(args.corpus, split, args.max_size << 20)
    if not files:
        raise SystemExit("[E] none of the files in split.json was found under %s" % args.corpus)
    if len(files) < expected:
        print("[W] found %d of %d files (missing files are skipped)" % (len(files), expected))

    # ---- extraction (parallel): full hash set of every file, pool of train files
    items = sorted(files.items(), key=lambda kv: (kv[1][1], kv[1][2], kv[0]))
    path_of = {v[0]: sha for sha, v in items}
    sets, pools = {}, {}
    tasks = [(v[0], window, sample, max_code) for _, v in items]
    print("[+] Extracting patterns from %d files with %d processes ..." % (len(tasks), args.workers))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (path, patterns) in enumerate(pool.map(_patterns, tasks, chunksize=2), 1):
            sha = path_of[path]
            hashes = np.fromiter((ox.pattern_hash(p) for p in patterns), np.uint64, len(patterns))
            sets[sha] = np.unique(hashes)
            if files[sha][2] == "train":
                good = odb.lookup(db_hashes, db_counts, hashes)
                kept = sorted((int(h), p) for h, p, g in zip(hashes, patterns, good) if g == 0)
                pools[sha] = [(h, p) for h, p in kept[:args.opcodes_max]]
            if i % 200 == 0 or i == len(tasks):
                print("[+] %d/%d files (%.0fs)" % (i, len(tasks), time.time() - t0))

    # ---- per family: train/test files
    fam_train, fam_test = defaultdict(list), defaultdict(list)
    for sha, (_, fam, part) in items:
        (fam_train if part == "train" else fam_test)[fam].append(sha)

    # yarGen's count: train samples whose pool contains the pattern
    count = Counter()
    pattern_fams = defaultdict(set)
    for sha, pool_ in pools.items():
        fam = files[sha][1]
        for _, p in pool_:
            count[p] += 1
            pattern_fams[p].add(fam)

    # ---- rows + ceiling
    test_ids = {}
    for sha, (_, _, part) in items:
        if part == "test":
            test_ids[sha] = len(test_ids)
    train_ids = {}
    for sha, (_, _, part) in items:
        if part == "train":
            train_ids[sha] = len(train_ids)

    covered_any = set()                     # test files some train sibling shares a pool pattern with
    covered_top = {k: set() for k in TOPK}  # ... with yarGen's top-k
    pairs = Counter()
    rows = 0
    out_path = os.path.join(args.out, "patterns.tsv.gz")
    with gzip.open(out_path, "wt", encoding="ascii", newline="\n") as out:
        out.write("family\ttrain_id\tcount\tsiblings\tfamilies\ttest\tpattern\n")
        for fam in sorted(fam_train):
            train, test = fam_train[fam], fam_test.get(fam, [])
            for sha in train:
                pool_ = [(h, p) for h, p in pools[sha] if count[p] < MAX_COUNT]
                if not pool_:
                    continue
                h = np.array([x for x, _ in pool_], np.uint64)
                sib = np.zeros(len(h), np.int32)
                for other in train:
                    if other != sha:
                        sib += np.isin(h, sets[other])
                hits = [np.isin(h, sets[t]) for t in test]
                ranked = {p: i for i, p in enumerate(yargen_rank([p for _, p in pool_], count))}
                for j, t in enumerate(test):
                    pairs["pairs"] += 1
                    if hits[j].any():
                        pairs["pairs_shared"] += 1
                        covered_any.add(t)
                        best = min(ranked[pool_[i][1]] for i in np.flatnonzero(hits[j]))
                        for k in TOPK:
                            if best < k:
                                covered_top[k].add(t)
                for i, (_, p) in enumerate(pool_):
                    tl = ";".join(str(test_ids[test[j]]) for j in range(len(test)) if hits[j][i])
                    out.write("%s\t%d\t%d\t%d\t%d\t%s\t%s\n" % (
                        fam, train_ids[sha], count[p], sib[i], len(pattern_fams[p]) - 1, tl, p))
                    rows += 1

    families = {fam: {"train": [train_ids[s] for s in fam_train[fam]],
                      "test": [test_ids[s] for s in fam_test.get(fam, [])]}
                for fam in sorted(set(fam_train) | set(fam_test))}
    with open(os.path.join(args.out, "families.json"), "w", encoding="utf-8") as f:
        json.dump(families, f, indent=1)

    n_test = sum(1 for t in test_ids if fam_train.get(files[t][1]))
    pct = lambda n: round(100.0 * n / max(n_test, 1), 1)
    stats = {
        "split": os.path.abspath(args.split), "opcodes_db": os.path.abspath(args.opcodes_db),
        "extraction": {"window": window, "sample": sample, "max_code": max_code, "opcodes_max": args.opcodes_max},
        "train_files": len(train_ids), "test_files": len(test_ids), "test_files_with_train_family": n_test,
        "rows": rows, "pairs": dict(pairs),
        "ceiling_pct": pct(len(covered_any)),
        "yargen_topk_pct": {str(k): pct(len(v)) for k, v in covered_top.items()},
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("[+] %d rows -> %s" % (rows, out_path))
    print("[=] test files with >= 1 pool pattern of a train sibling (ceiling): %.1f%%" % stats["ceiling_pct"])
    print("[=] ... with yarGen's top-k: %s" % ", ".join("top%s %.1f%%" % kv for kv in stats["yargen_topk_pct"].items()))
    print("[+] Done in %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    sys.exit(main())
