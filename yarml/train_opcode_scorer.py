"""Train the yarML opcode scorer on a dataset from yarml.build_opcode_dataset, and
compare its opcode choice with yarGen's.

Label: 1 if the pattern of a train file is also in another TRAIN file of its
family. Families are split into --folds folds; each fold is scored by a model
trained on the other folds, so every family is evaluated as unseen.

Evaluation (the metric that matters for the rules): for every train file the
patterns of its pool are ranked by a method and the top k are taken, like the
-n opcodes of a yarGen rule. A TEST file counts as covered if a train file of its
family has, in its top k, a pattern that the test file contains. Methods:

    yargen     training samples containing it, then fixed bytes, then text
    ml         model probability
    count+ml   training samples containing it, then model probability

"generic" is the share of chosen patterns that also occur in other families
(more risk of matching unrelated files).

    python -m yarml.train_opcode_scorer --data C:\\opcode_ds --out model\\opcode_scorer.npz

Writes <out> (the model for yarGen --opcodes-rank ml, trained on all families)
and <out without .npz>_metrics.json.
"""

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import SGDClassifier

from . import opcode_extractor as ox
from .opcode_scorer import DEFAULT_FEATURES, OpcodeScorer, vectorizer

TOPK = (1, 3, 5, 10)


def fold_of(family, folds, seed):
    h = hashlib.sha256(("%s:%s" % (seed, family)).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") % folds


def read_rows(path):
    cols = defaultdict(list)
    with gzip.open(path, "rt", encoding="ascii", newline="\n") as f:
        next(f)
        for line in f:
            fam, tid, count, sib, fams, test, pattern = line.rstrip("\n").split("\t")
            cols["family"].append(fam)
            cols["train_id"].append(int(tid))
            cols["count"].append(int(count))
            cols["siblings"].append(int(sib))
            cols["families"].append(int(fams))
            cols["test"].append([int(t) for t in test.split(";")] if test else [])
            cols["pattern"].append(pattern)
    for k in ("train_id", "count", "siblings", "families"):
        cols[k] = np.array(cols[k], np.int64)
    return cols


def auc(y, p):
    y = np.asarray(y)
    pos, neg = (y == 1).sum(), (y == 0).sum()
    if not pos or not neg:
        return float("nan")
    ranks = rankdata(p)  # ties averaged
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def fit(X, y, args):
    clf = SGDClassifier(loss="log_loss", alpha=args.alpha, max_iter=args.epochs, tol=None,
                        class_weight="balanced", random_state=args.seed)
    clf.fit(X, y)
    return clf.coef_.ravel().astype(np.float32), float(clf.intercept_[0])


def coverage(rows, groups, families, key, mask=None):
    """Test files covered by the top-k of each train file (k in TOPK), and the
    share of chosen patterns seen in other families."""
    test_fam = {t: fam for fam, d in families.items() for t in d["test"]}
    covered = {k: set() for k in TOPK}
    generic = {k: [0, 0] for k in TOPK}
    for tid, idx in groups.items():
        if mask is not None and not mask[idx[0]]:
            continue
        order = sorted(idx, key=key)
        for k in TOPK:
            top = order[:k]
            for i in top:
                covered[k].update(rows["test"][i])
                generic[k][0] += rows["families"][i] > 0
                generic[k][1] += 1
    fams = {rows["family"][idx[0]] for tid, idx in groups.items() if mask is None or mask[idx[0]]}
    n_test = sum(1 for t, fam in test_fam.items() if fam in fams)
    return {"k%d" % k: {"covered_pct": round(100.0 * len(covered[k]) / max(n_test, 1), 1),
                        "generic_pct": round(100.0 * generic[k][0] / max(generic[k][1], 1), 1)}
            for k in TOPK}, n_test


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the yarML opcode scorer")
    ap.add_argument("--data", required=True, help="Directory from yarml.build_opcode_dataset")
    ap.add_argument("--out", required=True, help="Model file, e.g. model\\opcode_scorer.npz")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=1e-6, help="L2 regularization (SGD)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--n-features", type=int, default=DEFAULT_FEATURES["n_features"])
    ap.add_argument("--ngram-max", type=int, default=DEFAULT_FEATURES["ngram_range"][1])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    t0 = time.time()
    rows = read_rows(os.path.join(args.data, "patterns.tsv.gz"))
    with open(os.path.join(args.data, "families.json"), encoding="utf-8") as f:
        families = json.load(f)
    n = len(rows["pattern"])
    print("[+] %d patterns from %d train files (%.0fs)" % (n, len(set(rows["train_id"].tolist())), time.time() - t0))

    meta = {"n_features": args.n_features, "ngram_range": [1, args.ngram_max],
            "label": "in another train file of the same family", "data": os.path.abspath(args.data)}
    vec = vectorizer(meta["n_features"], meta["ngram_range"])
    X = vec.transform(rows["pattern"])
    y = (rows["siblings"] > 0).astype(np.int32)
    multi = np.array([len(families[f]["train"]) >= 2 for f in rows["family"]])  # label defined
    fold = np.array([fold_of(f, args.folds, args.seed) for f in rows["family"]])
    fixed = np.array([ox.fixed_bytes(s) for s in rows["pattern"]])
    print("[+] features done, %d positives / %d labelled rows (%.0fs)" % (y[multi].sum(), multi.sum(), time.time() - t0))

    # ---- out-of-fold predictions
    p = np.zeros(n)
    test_hit = np.array([bool(t) for t in rows["test"]], np.int32)
    fold_auc = []  # per fold: scores of different models are not comparable
    for k in range(args.folds):
        tr, te = multi & (fold != k), fold == k
        coef, b = fit(X[tr], y[tr], args)
        p[te] = 1.0 / (1.0 + np.exp(-(X[te] @ coef + b)))
        lab = te & multi
        fold_auc.append((auc(y[lab], p[lab]), auc(test_hit[te], p[te]), auc(test_hit[te], rows["count"][te] + 1e-3 * fixed[te])))
        print("[+] fold %d/%d: train %d rows, scored %d (%.0fs)" % (k + 1, args.folds, tr.sum(), te.sum(), time.time() - t0))

    groups = defaultdict(list)
    for i, tid in enumerate(rows["train_id"].tolist()):
        groups[tid].append(i)
    count, pat = rows["count"], rows["pattern"]
    methods = {
        "yargen": lambda i: (-count[i], -fixed[i], pat[i]),
        "ml": lambda i: (-p[i], pat[i]),
        "count+ml": lambda i: (-count[i], -p[i], pat[i]),
    }
    results, n_test = {}, 0
    for name, key in methods.items():
        results[name], n_test = coverage(rows, groups, families, key)
    # the same, only for train files whose family has a single train file (no count signal)
    single = np.array([len(families[f]["train"]) == 1 for f in rows["family"]])
    results_single = {}
    n_single = 0
    if single.any():
        for name, key in methods.items():
            results_single[name], n_single = coverage(rows, groups, families, key, single)

    metrics = {
        "rows": n, "labelled_rows": int(multi.sum()), "positives": int(y[multi].sum()),
        "auc_mean_over_folds": {name: round(float(np.nanmean([a[i] for a in fold_auc])), 4) for i, name in
                                enumerate(("label_ml", "test_hit_ml", "test_hit_yargen_count"))},
        "test_files": n_test, "coverage": results,
        "single_train_file_families": {"test_files": n_single, "coverage": results_single},
        "params": {k: v for k, v in vars(args).items() if k not in ("data", "out")},
    }

    # ---- final model on every labelled row
    coef, b = fit(X[multi], y[multi], args)
    out = args.out if args.out.endswith(".npz") else args.out + ".npz"
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    OpcodeScorer(coef, b, meta).save(out)
    check = OpcodeScorer.load(out).score(pat[:1000])
    ref = 1.0 / (1.0 + np.exp(-(X[:1000] @ coef + b)))
    metrics["reload_max_diff"] = float(np.abs(check - ref).max())
    metrics["seconds"] = round(time.time() - t0, 1)
    with open(out[:-4] + "_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    a = metrics["auc_mean_over_folds"]
    print("[=] AUC on unseen families (mean of folds): label %.3f, test hit %.3f (yarGen count: %.3f)" % (
        a["label_ml"], a["test_hit_ml"], a["test_hit_yargen_count"]))
    print("[=] test files covered by the top-k of a train sibling (%d test files):" % n_test)
    for name, r in results.items():
        print("    %-9s %s" % (name, "  ".join("%s %5.1f%% (generic %4.1f%%)" % (
            k, v["covered_pct"], v["generic_pct"]) for k, v in r.items())))
    print("[+] Model -> %s, metrics -> %s (%.0fs)" % (out, out[:-4] + "_metrics.json", time.time() - t0))


if __name__ == "__main__":
    sys.exit(main())
