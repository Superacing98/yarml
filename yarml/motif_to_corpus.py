"""Organise the MOTIF dataset into the corpus layout used by yarml.experiment.

MOTIF (https://github.com/boozallen/MOTIF) ships the disarmed samples as
MOTIF_defanged/MOTIF_<md5> and the labels in dataset/motif_dataset.jsonl
(fields md5, sha256, reported_family, report_date, ...). The md5 in the file
name is the hash *before* disarming, so files are matched by name, not by hash.

Result:
    <corpus>/<family>/MOTIF_<md5>
    <corpus>_manifest.csv            md5, sha256, family, folder, aliases, report_date, file
                                     (next to the corpus, not inside: experiment.py would
                                      treat a file in the corpus root as a sample)

Usage (run it inside the analysis VM):
    python -m yarml.motif_to_corpus ^
        --motif-dir C:\\Users\\super\\Desktop\\motif_raw\\MOTIF_defanged ^
        --jsonl     C:\\Users\\super\\Desktop\\MOTIF\\dataset\\motif_dataset.jsonl ^
        --corpus    C:\\Users\\super\\Desktop\\corpus
"""

import argparse
import csv
import json
import os
import re
import shutil
import sys
from collections import Counter

MD5_RE = re.compile(r"([0-9a-fA-F]{32})")
WINDOWS_RESERVED = {"con", "prn", "aux", "nul"} | {"com%d" % i for i in range(1, 10)} | \
                   {"lpt%d" % i for i in range(1, 10)}


def family_folder(name):
    """Family name -> safe folder name (lower case, [a-z0-9._-])."""
    safe = re.sub(r"[^a-z0-9._-]+", "_", name.strip().lower()).strip("._")
    if not safe:
        safe = "unknown"
    if safe in WINDOWS_RESERVED:
        safe += "_"
    return safe


def load_labels(jsonl_path):
    """md5 -> record. Reads line by line: the file also holds EMBER features."""
    labels = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                print("[W] %s:%d is not valid JSON, skipped" % (jsonl_path, lineno))
                continue
            md5 = str(rec.get("md5", "")).lower()
            family = rec.get("reported_family")
            if not MD5_RE.fullmatch(md5) or not family:
                continue
            aliases = rec.get("aliases") or []
            labels[md5] = {
                "md5": md5,
                "sha256": rec.get("sha256", ""),
                "family": str(family),
                "aliases": ";".join(aliases) if isinstance(aliases, list) else str(aliases),
                "report_date": rec.get("report_date", ""),
            }
    return labels


def place(src, dst, mode):
    if mode == "move":
        shutil.move(src, dst)
        return
    if mode == "link":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass  # different volume or no hard-link support: fall back to copy
    shutil.copy2(src, dst)


def main(argv=None):
    p = argparse.ArgumentParser(description="Sort MOTIF samples into <corpus>/<family>/ folders")
    p.add_argument("--motif-dir", required=True, help="Folder with the extracted MOTIF_<md5> files")
    p.add_argument("--jsonl", required=True, help="MOTIF dataset/motif_dataset.jsonl")
    p.add_argument("--corpus", required=True, help="Output corpus folder")
    p.add_argument("--min-family-size", type=int, default=2,
                   help="Leave out families with fewer samples (default 2; experiment.py needs >= 2)")
    p.add_argument("--mode", choices=["link", "copy", "move"], default="link",
                   help="link = hard link, no extra disk space (default); copy; move")
    p.add_argument("--manifest", help="CSV with the labels (default: <corpus>_manifest.csv)")
    p.add_argument("--dry-run", action="store_true", help="Only print what would be done")
    args = p.parse_args(argv)

    for path, kind in ((args.motif_dir, "folder"), (args.jsonl, "file")):
        if not (os.path.isdir(path) if kind == "folder" else os.path.isfile(path)):
            raise SystemExit("[E] %s not found: %s" % (kind, os.path.abspath(path)))

    print("[+] Loading labels from %s ..." % args.jsonl)
    labels = load_labels(args.jsonl)
    print("[+] Labels: %d samples, %d families" % (len(labels), len({r["family"] for r in labels.values()})))

    matched, unmatched = [], []
    for name in sorted(os.listdir(args.motif_dir)):
        src = os.path.join(args.motif_dir, name)
        if not os.path.isfile(src):
            continue
        m = MD5_RE.search(name)
        rec = labels.get(m.group(1).lower()) if m else None
        (matched if rec else unmatched).append((src, rec))

    # Two spellings of a family may give the same folder name; group by folder.
    sizes = Counter(family_folder(rec["family"]) for _, rec in matched)
    keep = {fam for fam, n in sizes.items() if n >= args.min_family_size}
    dropped = {fam: n for fam, n in sizes.items() if fam not in keep}

    corpus = os.path.abspath(args.corpus)
    rows, placed, existing = [], 0, 0
    for src, rec in matched:
        fam = family_folder(rec["family"])
        if fam not in keep:
            continue
        dst_dir = os.path.join(corpus, fam)
        dst = os.path.join(dst_dir, os.path.basename(src))
        rows.append(dict(rec, folder=fam, file=dst))
        if args.dry_run:
            continue
        os.makedirs(dst_dir, exist_ok=True)
        if os.path.exists(dst):
            existing += 1
            continue
        place(src, dst, args.mode)
        placed += 1

    print("[+] Files in %s: %d  matched: %d  without label: %d" % (
        args.motif_dir, len(matched) + len(unmatched), len(matched), len(unmatched)))
    print("[+] Families kept (>= %d samples): %d with %d samples" % (
        args.min_family_size, len(keep), len(rows)))
    print("[+] Families left out (too small): %d with %d samples" % (len(dropped), sum(dropped.values())))
    if unmatched:
        print("[W] No label for: %s%s" % (", ".join(os.path.basename(s) for s, _ in unmatched[:5]),
                                         " ..." if len(unmatched) > 5 else ""))
    top = sorted(((sizes[f], f) for f in keep), reverse=True)[:15]
    print("[+] Largest families: " + ", ".join("%s=%d" % (f, n) for n, f in top))

    if args.dry_run:
        print("[+] Dry run: nothing written")
        return 0

    os.makedirs(corpus, exist_ok=True)
    manifest = os.path.abspath(args.manifest or os.path.normpath(corpus) + "_manifest.csv")
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["md5", "sha256", "family", "folder", "aliases", "report_date", "file"])
        w.writeheader()
        w.writerows(rows)
    print("[+] %s: %d files %s, %d already present" % (
        corpus, placed, {"link": "hard-linked", "copy": "copied", "move": "moved"}[args.mode], existing))
    print("[+] Manifest: %s" % manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
