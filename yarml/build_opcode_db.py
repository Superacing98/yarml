"""Build the goodware opcode database for the Capstone opcode patterns.

For every PE file of the database half of a goodware split (yarml.goodware_split)
the patterns of yarml.opcode_extractor are hashed (64 bit). The database keeps,
for every hash, the number of goodware files that contain it.

    python -m yarml.build_opcode_db --split results\\goodware_split.json --out dbs\\good-capopcodes.npz

Writes:
  <out>              numpy npz: hashes (uint64, sorted), counts (uint32), meta (JSON:
                     window, sample, max_code, files). yarGen reads the extraction
                     parameters from here, so rules and database always agree.
  <out>_sample.tsv.gz  a random sample of pattern texts with their goodware count
                     (negatives for the ML opcode scorer, point 4)

Disassembly is slow in Python (about 2 s per MB of code), so files are processed
in parallel (--workers, default: CPU count).
"""

import argparse
import gzip
import json
import os
import random
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import opcode_extractor as ox

SAMPLE_PER_FILE = 64


def _file_patterns(task):
    path, window, sample, max_code = task
    try:
        with open(path, "rb") as f:
            data = f.read()
        if ox.parse_pe(data) is None:
            return path, None, []
        patterns = ox.extract_patterns(data, window, sample, max_code)
    except Exception as e:  # a broken PE must not stop a run of hours
        return path, "error: %s" % e, []
    hashes = np.unique(np.fromiter((ox.pattern_hash(p) for p in patterns), np.uint64, len(patterns)))
    rng = random.Random(zlib.crc32(path.encode("utf-8", "replace")))
    texts = rng.sample(patterns, min(SAMPLE_PER_FILE, len(patterns)))
    return path, hashes, texts


def merge(parts):
    """[(hashes, counts)] -> (unique hashes, summed counts)"""
    h = np.concatenate([p[0] for p in parts])
    c = np.concatenate([p[1] for p in parts])
    order = np.argsort(h, kind="stable")
    h, c = h[order], c[order]
    uniq, first = np.unique(h, return_index=True)
    return uniq, np.add.reduceat(c, first).astype(np.uint32) if len(h) else c


def load_db(path):
    """-> (hashes, counts, meta)"""
    with np.load(path) as z:
        return z["hashes"], z["counts"], json.loads(str(z["meta"]))


def lookup(db_hashes, db_counts, hashes):
    """Goodware count of every hash (0 if absent)."""
    hashes = np.asarray(hashes, np.uint64)
    if not len(db_hashes):
        return np.zeros(len(hashes), np.uint32)
    idx = np.searchsorted(db_hashes, hashes)
    idx[idx == len(db_hashes)] = 0
    return np.where(db_hashes[idx] == hashes, db_counts[idx], 0)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the goodware opcode database")
    ap.add_argument("--split", required=True, help="JSON from yarml.goodware_split (uses db_unique)")
    ap.add_argument("--out", required=True, help="Output .npz, e.g. dbs\\good-capopcodes.npz")
    ap.add_argument("--window", type=int, default=ox.DEFAULT_WINDOW)
    ap.add_argument("--sample", type=int, default=ox.DEFAULT_SAMPLE)
    ap.add_argument("--max-code", type=int, default=ox.DEFAULT_MAX_CODE >> 20, help="MB of code per file")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--limit", type=int, default=0, help="only the first N files (tests)")
    args = ap.parse_args(argv)

    with open(args.split, encoding="utf-8") as f:
        files = json.load(f)["db_unique"]
    if args.limit:
        files = files[:args.limit]
    max_code = args.max_code << 20
    print("[+] %d goodware files, window %d, sample 1/%d, %d workers" % (
        len(files), args.window, args.sample, args.workers))

    t0 = time.time()
    parts, pending, pending_n = [], [], 0
    pe_files = errors = 0
    texts = []
    tasks = [(p, args.window, args.sample, max_code) for p in files]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (path, hashes, sample) in enumerate(pool.map(_file_patterns, tasks, chunksize=4), 1):
            if isinstance(hashes, str):
                errors += 1
                print("[W] %s: %s" % (path, hashes))
            elif hashes is not None:
                pe_files += 1
                pending.append((hashes, np.ones(len(hashes), np.uint32)))
                pending_n += len(hashes)
                texts.extend(sample)
            if pending_n > 20_000_000:  # keep memory bounded
                parts = [merge(parts + pending)]
                pending, pending_n = [], 0
            if i % 500 == 0 or i == len(files):
                el = time.time() - t0
                print("[+] %d/%d files, %d PE, %.0fs elapsed, ~%.0f min left" % (
                    i, len(files), pe_files, el, el / i * (len(files) - i) / 60))
    hashes, counts = merge(parts + pending) if parts or pending else (np.zeros(0, np.uint64), np.zeros(0, np.uint32))

    meta = {"window": args.window, "sample": args.sample, "max_code": max_code, "files": len(files),
            "pe_files": pe_files, "errors": errors, "patterns": int(len(hashes)),
            "extractor": "yarml.opcode_extractor", "split": os.path.abspath(args.split)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, hashes=hashes, counts=counts, meta=json.dumps(meta))

    sample_path = os.path.splitext(args.out)[0] + "_sample.tsv.gz"
    uniq = sorted(set(texts))
    goodcount = lookup(hashes, counts, [ox.pattern_hash(t) for t in uniq])
    with gzip.open(sample_path, "wt", encoding="ascii", newline="\n") as f:
        f.write("goodware_files\tpattern\n")
        for t, c in zip(uniq, goodcount):
            f.write("%d\t%s\n" % (c, t))
    print("[+] %d patterns from %d PE files (%d errors) -> %s, sample of %d -> %s  (%.0fs)" % (
        len(hashes), pe_files, errors, args.out, len(uniq), sample_path, time.time() - t0))


if __name__ == "__main__":
    sys.exit(main())
