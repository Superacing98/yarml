"""Build the training set of the yarML string scorer (v3).

The model must tell how good a string is as a YARA indicator. The labels follow
that goal (unlike the v2 data, where 1 only meant "seen in some malware file"):

    1  "family"   in >= --min-family-files files of one family, in at most
                  --max-families families, and absent from the yarGen goodware DB
    0  "goodware" in the yarGen goodware DB (also when it occurs in malware: these
                  strings are the ones that cause false positives)
    0  "generic"  in >= --generic-families different families (runtime / compiler
                  strings such as " Type Descriptor'" or "network reset")
    0  "random"   random strings of the goodware DB, to cover what yarGen sees

Strings found in a single file are left out: they are mostly noise from packed
or encrypted data and say nothing about what recurs in a family.

Strings are extracted with yarGen's own extract_strings() and keep yarGen's form
(escaped \\ and \\", "UTF16LE:" marker removed), i.e. exactly what --ml scores.

Malware: only the TRAIN files of an experiment (its split.json), never the test
files. Goodware: the yarGen DBs in ./dbs, never the goodware used to measure false
positives. A validation set is made of whole families (--val-ratio), so its
strings come from families the model has not seen.

    python -m yarml.build_string_dataset --corpus C:\\corpus --split C:\\results\\run3\\split.json --out C:\\dataset_v3

Output (in --out): train.tsv.gz, val.tsv.gz (label, kind, string) and stats.json.
Run it where the malware is (the analysis VM): the files contain malware strings.
"""

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
import types
from collections import Counter

from . import evaluate as ev

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIDE = "UTF16LE:"


def load_yargen(path):
    """Import yarGen.py as a module to reuse its string extraction."""
    spec = importlib.util.spec_from_file_location("yargen_module", path)
    mod = importlib.util.module_from_spec(spec)
    argv, sys.argv = sys.argv, [path]
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = argv
    mod.args = types.SimpleNamespace(s=128, debug=False)
    return mod


def model_form(raw):
    """yarGen strips the UTF16LE marker before scoring (filter_string_set)."""
    return raw[len(WIDE):] if raw.startswith(WIDE) else raw


def usable(s):
    return s and "\t" not in s and "\n" not in s and "\r" not in s


def stable_fraction(text, seed):
    h = hashlib.sha256(("%s:%s" % (seed, text)).encode("utf-8", "surrogateescape")).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def train_files(corpus, split_path, max_size):
    with open(split_path, "r", encoding="utf-8") as f:
        wanted = {k.lower(): v for k, v in json.load(f)["train"].items()}
    found = {}
    for path in ev.iter_files(corpus, max_size):
        sha = ev.sha256_file(path)
        if sha in wanted and sha not in found:
            found[sha] = (path, wanted[sha])
    return found, len(wanted)


def main(argv=None):
    p = argparse.ArgumentParser(description="Build the v3 string scorer dataset (run it on the analysis VM)")
    p.add_argument("--corpus", required=True, help="Malware corpus (sub-folders = families)")
    p.add_argument("--split", required=True, help="split.json of an experiment: only its train files are used")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--dbs", default=os.path.join(ROOT, "dbs"), help="yarGen goodware DB folder (default ./dbs)")
    p.add_argument("--yargen", default=os.path.join(ROOT, "yarGen.py"))
    p.add_argument("--min-family-files", type=int, default=2)
    p.add_argument("--max-families", type=int, default=3)
    p.add_argument("--generic-families", type=int, default=5)
    p.add_argument("--neg-ratio", type=float, default=2.0, help="negatives per positive (default 2)")
    p.add_argument("--hard-share", type=float, default=0.5,
                   help="share of negatives taken from goodware/generic strings seen in malware (default 0.5)")
    p.add_argument("--val-ratio", type=float, default=0.2, help="share of families kept for validation")
    p.add_argument("--max-size", type=int, default=20, help="skip files larger than N MB (default 20)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)

    # ---- malware train files
    print("[+] Hashing corpus to find the train files of %s ..." % args.split)
    files, expected = train_files(args.corpus, args.split, args.max_size * 1024 * 1024)
    if not files:
        raise SystemExit("[E] none of the train files in split.json was found under %s" % args.corpus)
    if len(files) < expected:
        print("[W] found %d of %d train files (missing files are skipped)" % (len(files), expected))
    families = sorted({fam for _, fam in files.values()})
    val_fams = {f for f in families if stable_fraction(f, args.seed) < args.val_ratio}
    print("[+] %d train files, %d families (%d for validation)" % (len(files), len(families), len(val_fams)))

    yg = load_yargen(args.yargen)
    file_fam, occ = [], {}          # occ: raw string -> list of file ids
    for i, (sha, (path, fam)) in enumerate(sorted(files.items())):
        with open(path, "rb") as f:
            data = f.read()
        fid = len(file_fam)
        file_fam.append(fam)
        for s in set(yg.extract_strings(data)):
            lst = occ.get(s)
            if lst is None:
                occ[s] = [fid]
            else:
                lst.append(fid)
        if (i + 1) % 100 == 0 or i + 1 == len(files):
            print("[+] extracted %d/%d files, %d distinct strings (%.0fs)" % (
                i + 1, len(files), len(occ), time.time() - t0))

    # ---- goodware DB: counts for malware strings + a random sample of the rest
    print("[+] Reading goodware DBs from %s ..." % args.dbs)
    good = {}
    reservoir, seen, k_res = [], 0, 3_000_000
    db_files = sorted(f for f in os.listdir(args.dbs) if f.startswith("good-strings") and f.endswith(".db"))
    if not db_files:
        raise SystemExit("[E] no good-strings*.db in %s" % args.dbs)
    for name in db_files:
        with gzip.open(os.path.join(args.dbs, name), "rb") as f:
            part = json.loads(f.read())
        for s, count in part.items():
            if s in occ:
                good[s] = good.get(s, 0) + count
                continue
            seen += 1
            if len(reservoir) < k_res:
                reservoir.append(s)
            else:
                j = rng.randrange(seen)
                if j < k_res:
                    reservoir[j] = s
        print("[+]   %s: %d malware strings found in goodware so far" % (name, len(good)))
        del part

    # ---- labels
    pos, hard_good, hard_generic = {}, {}, {}
    skipped = Counter()
    for raw, fids in occ.items():
        s = model_form(raw)
        if not usable(s):
            skipped["unusable"] += 1
            continue
        fams = Counter(file_fam[i] for i in fids)
        # val only if every file is from a validation family: a string shared with a
        # train family is seen in training, so it goes to train (never in val)
        split = "val" if all(f in val_fams for f in fams) else "train"
        if raw in good:
            hard_good[s] = split
        elif len(fams) >= args.generic_families:
            hard_generic[s] = split
        elif len(fams) <= args.max_families and max(fams.values()) >= args.min_family_files:
            pos[s] = split
        else:
            skipped["single file" if len(fids) == 1 else "ambiguous"] += 1
    # the same text can come from an ASCII and a wide string: a negative wins
    for s in list(pos):
        if s in hard_good or s in hard_generic:
            del pos[s]
    del occ

    n_neg = int(len(pos) * args.neg_ratio)
    hard = [(s, "goodware", sp) for s, sp in hard_good.items()] + \
           [(s, "generic", sp) for s, sp in hard_generic.items()]
    rng.shuffle(hard)
    hard = hard[:int(n_neg * args.hard_share)]
    taken = {s for s, _, _ in hard} | set(pos)
    rand = []
    for raw in reservoir:
        s = model_form(raw)
        if usable(s) and s not in taken:
            taken.add(s)
            rand.append((s, "random", "val" if stable_fraction(s, args.seed) < args.val_ratio else "train"))
        if len(rand) >= n_neg - len(hard):
            break

    rows = [(1, "family", s, sp) for s, sp in pos.items()] + [(0, k, s, sp) for s, k, sp in hard + rand]
    rng.shuffle(rows)
    counts = Counter((sp, kind) for _, kind, _, sp in rows)
    for sp in ("train", "val"):
        with gzip.open(os.path.join(args.out, "%s.tsv.gz" % sp), "wt", encoding="utf-8",
                       errors="surrogateescape", newline="\n") as f:
            f.write("label\tkind\tstring\n")
            for label, kind, s, rsp in rows:
                if rsp == sp:
                    f.write("%d\t%s\t%s\n" % (label, kind, s))

    stats = {
        "split": os.path.abspath(args.split), "train_files": len(files), "families": len(families),
        "val_families": sorted(val_fams), "goodware_db_files": db_files,
        "params": {k: v for k, v in vars(args).items() if k not in ("corpus", "out", "dbs", "yargen", "split")},
        "available": {"family": len(pos), "goodware": len(hard_good), "generic": len(hard_generic),
                      "random_pool": len(reservoir)},
        "skipped": dict(skipped),
        "rows": {"%s/%s" % k: v for k, v in sorted(counts.items())},
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("[+] available: %s" % stats["available"])
    print("[+] rows: %s" % stats["rows"])
    print("[+] Dataset written to %s (%.0fs)" % (args.out, time.time() - t0))


if __name__ == "__main__":
    sys.exit(main())
