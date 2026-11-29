"""Split the goodware into a database half and an evaluation half.

A goodware database (e.g. the opcode one from yarml.build_opcode_db) must not be
built from the files that later measure the false positives, or every FP would
be filtered out by construction. The split is by content: identical files (the
same DLL shipped by several programs) always land in the same half.

    python -m yarml.goodware_split -g "C:\\Program Files" --out results\\goodware_split.json

Writes {"meta": ..., "db": [paths], "db_unique": [one path per content], "eval": [paths]}.
Use "db_unique" to build databases and to validate rules (yarml.validate_rules),
and "eval" in yarml.experiment --goodware-split.
"""

import argparse
import datetime
import json
import os
import sys
import time

from . import evaluate as ev


def split_goodware(paths, db_ratio):
    """paths -> (db, db_unique, eval) lists. A content goes to db if its sha256 < ratio."""
    db, db_unique, ev_files = [], [], []
    seen = set()
    t0 = time.time()
    for i, path in enumerate(paths, 1):
        try:
            digest = ev.sha256_file(path)
        except OSError:
            continue
        if int(digest[:8], 16) / 2.0 ** 32 < db_ratio:
            db.append(path)
            if digest not in seen:
                seen.add(digest)
                db_unique.append(path)
        else:
            ev_files.append(path)
        if i % 5000 == 0:
            print("[+] hashed %d/%d files (%.0fs)" % (i, len(paths), time.time() - t0))
    return db, db_unique, ev_files


def load_eval_files(split_path, max_size=0):
    """The evaluation half of a split file (files that no longer exist are skipped)."""
    return load_split_files(split_path, "eval", max_size)


def load_split_files(split_path, part, max_size=0):
    """One part of a split file: "eval", "db" or "db_unique" (missing files are skipped)."""
    with open(split_path, encoding="utf-8") as f:
        files = json.load(f)[part]
    out = []
    for p in files:
        try:
            if os.path.isfile(p) and not (max_size and os.path.getsize(p) > max_size):
                out.append(p)
        except OSError:
            pass
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Split goodware into database / evaluation halves")
    ap.add_argument("-g", "--goodware", action="append", required=True, help="Goodware dir (repeatable)")
    ap.add_argument("--out", required=True, help="Output JSON")
    ap.add_argument("--db-ratio", type=float, default=0.5, help="Share of contents for the database (default 0.5)")
    ap.add_argument("--max-size", type=int, default=10, help="Skip files larger than N MB (default 10, as yarGen)")
    args = ap.parse_args(argv)

    paths = [p for g in args.goodware for p in ev.iter_files(g, args.max_size * 1024 * 1024)]
    print("[+] %d goodware files" % len(paths))
    db, db_unique, ev_files = split_goodware(paths, args.db_ratio)
    meta = {"date": datetime.datetime.now().isoformat(timespec="seconds"),
            "goodware": [os.path.abspath(g) for g in args.goodware], "db_ratio": args.db_ratio,
            "max_size": args.max_size, "db_files": len(db), "db_unique": len(db_unique), "eval_files": len(ev_files)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "db": db, "db_unique": db_unique, "eval": ev_files}, f, indent=1)
    print("[+] db: %d files (%d unique), eval: %d files -> %s" % (len(db), len(db_unique), len(ev_files), args.out))


if __name__ == "__main__":
    sys.exit(main())
