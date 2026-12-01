"""Train a deep string ranker and compare its choice of rule strings with yarGen's,
on a dataset from yarml.build_string_ranking.

Model: a character-level CNN with three kernel sizes (3, 5, 7) over the string,
plus a small dense branch over context features:
    count of train files with the string (log), count >= 2, length, wide,
    entropy, share of digits / upper / lower / other characters, hex-like.
The label is `held_out`, "the string is in a sibling set aside for this file".
In training the count is `count_wo`, the count without that sibling. So the model
learns what yarGen could know: from the known samples, predict an unseen one.
When the model ranks (and is evaluated), the count is the full one, as in yarGen.

Families are split into --folds folds; each fold is scored by a model trained on
the other folds, so every family is evaluated as unseen.

Evaluation: for every train file with a yarGen simple rule of N strings, every
method picks N strings from the file's candidates:
    yargen       the strings of the real rule (measured by build_string_ranking)
    count        most train files first, then longer
    model        model probability
    count+model  most train files first, then model probability
A test file is covered at k if a train file of its family has, among its N
picked strings, at least k that the test file contains. k = 8 is yarGen's
"8 of them"; k = 1 is a single "$x" string.

    python -m yarml.train_string_ranker --data C:\\string_ranking --out model\\string_ranker

Writes <out>_metrics.json (and with --save the final model <out>.h5 and <out>.json).
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import rankdata

MAX_LEN = 128
VOCAB = 98          # 0 = padding, 1..96 = chars 0x1f..0x7e, 97 = anything else
WIDE = "UTF16LE:"
TOPK = (1, 2, 4, 8)
CTX = ["log_count", "count_ge2", "length", "long", "wide", "entropy", "digits", "upper", "lower", "other", "hex"]
METHODS = ("yargen", "count", "model", "count+model")


# ------------------------------------------------------------------ data
def read_rows(path):
    rows = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8", errors="surrogateescape", newline="\n") as f:
        next(f)
        for line in f:
            fam, tid, count, count_wo, held, sib, in_y, test, s = line.rstrip("\n").split("\t", 8)
            rows["family"].append(fam)
            rows["train_id"].append(int(tid))
            rows["count"].append(int(count))
            rows["count_wo"].append(int(count_wo))
            rows["held_out"].append(int(held))
            rows["in_yargen"].append(int(in_y))
            rows["test"].append(tuple(int(t) for t in test.split(";")) if test else ())
            rows["string"].append(s)
    for k in ("train_id", "count", "count_wo", "held_out", "in_yargen"):
        rows[k] = np.array(rows[k], np.int32)
    return rows


def read_yargen(path):
    """train_id -> (number of rule strings, {test id: rule strings found})"""
    out = {}
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            fam, tid, n, _, found = line.rstrip("\n").split("\t")
            hits = {}
            for part in filter(None, found.split(";")):
                t, k = part.split(":")
                hits[int(t)] = int(k)
            out[int(tid)] = (int(n), hits)
    return out


def text_of(s):
    return (s[len(WIDE):], 1.0) if s.startswith(WIDE) else (s, 0.0)


def encode(strings):
    X = np.zeros((len(strings), MAX_LEN), np.int32)
    for r, s in enumerate(strings):
        b = np.frombuffer(text_of(s)[0][:MAX_LEN].encode("latin-1", "replace"), np.uint8).astype(np.int32) - 0x1e
        b[(b < 1) | (b > 96)] = 97
        X[r, :len(b)] = b
    return X


def static_context(strings):
    """Context features that do not depend on the count (columns 2.. of CTX)."""
    F = np.zeros((len(strings), len(CTX) - 2), np.float32)
    for r, s in enumerate(strings):
        t, wide = text_of(s)
        n = len(t) or 1
        freq = Counter(t)
        ent = -sum(c / n * math.log2(c / n) for c in freq.values())
        digits = sum(ch.isdigit() for ch in t)
        upper = sum(ch.isupper() for ch in t)
        lower = sum(ch.islower() for ch in t)
        F[r] = (min(len(t), MAX_LEN) / MAX_LEN, len(t) >= MAX_LEN, wide, ent / 8.0, digits / n, upper / n,
                lower / n, (n - digits - upper - lower) / n, all(ch in "0123456789abcdefABCDEF" for ch in t))
    return F


def with_count(static, count):
    c = np.clip(count, 1, 9).astype(np.float32)
    return np.hstack([(np.log(c) / np.log(9.0))[:, None], (c >= 2)[:, None].astype(np.float32), static])


def fold_of(family, folds, seed):
    h = hashlib.sha256(("%s:%s" % (seed, family)).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") % folds


def auc(y, p):
    y = np.asarray(y)
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    if not pos or not neg:
        return float("nan")
    r = rankdata(p)
    return float((r[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


# ----------------------------------------------------------------- model
def build_model(args):
    from tensorflow import keras
    L = keras.layers
    chars = keras.Input((MAX_LEN,), dtype="int32", name="chars")
    ctx = keras.Input((len(CTX),), name="ctx")
    e = L.Embedding(VOCAB, args.embedding)(chars)
    branches = [L.GlobalMaxPooling1D()(L.Conv1D(args.filters, k, activation="relu", padding="same")(e))
                for k in (3, 5, 7)]
    h = L.Concatenate()(branches + [L.Dense(32, activation="relu")(ctx)])
    h = L.Dropout(0.3)(L.Dense(args.dense, activation="relu")(h))
    model = keras.Model([chars, ctx], L.Dense(1, activation="sigmoid")(h))
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                  metrics=[keras.metrics.AUC(name="auc")])
    return model


def fit(idx, rows, static, args, rng):
    from tensorflow import keras
    if len(idx) > args.max_train:
        idx = np.sort(rng.choice(idx, args.max_train, replace=False))
    y = rows["held_out"][idx].astype(np.float32)
    X = encode([rows["string"][i] for i in idx])
    C = with_count(static[idx], rows["count_wo"][idx])
    pos = max(float(y.sum()), 1.0)
    weight = {0: 1.0, 1: min((len(y) - pos) / pos, 10.0)}
    model = build_model(args)
    model.fit([X, C], y, epochs=args.epochs, batch_size=args.batch, validation_split=0.05, class_weight=weight,
              verbose=1 if sys.stdout.isatty() else 2,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=1,
                                                       restore_best_weights=True)])
    return model, len(idx)


def predict(model, idx, rows, static, args):
    out = np.zeros(len(idx), np.float32)
    for a in range(0, len(idx), args.chunk):
        part = idx[a:a + args.chunk]
        X = encode([rows["string"][i] for i in part])
        C = with_count(static[part], rows["count"][part])
        out[a:a + len(part)] = model.predict([X, C], batch_size=4096, verbose=0).ravel()
    return out


# ------------------------------------------------------------ evaluation
def coverage(rows, p, yargen, families):
    test_family = {t["id"]: fam for fam, d in families.items() for t in d["test"]}
    by_file = defaultdict(list)
    for i, tid in enumerate(rows["train_id"].tolist()):
        by_file[tid].append(i)
    lengths = np.array([len(text_of(s)[0]) for s in rows["string"]])
    count = rows["count"]
    keys = {
        "count": lambda i: (-count[i], -lengths[i], rows["string"][i]),
        "model": lambda i: (-p[i], rows["string"][i]),
        "count+model": lambda i: (-count[i], -p[i], rows["string"][i]),
    }
    covered = {m: {k: set() for k in TOPK} for m in METHODS}
    picked_in_yargen = Counter()
    for tid, (n, hits) in yargen.items():
        for t, k_found in hits.items():
            for k in TOPK:
                if k_found >= k:
                    covered["yargen"][k].add(t)
        idx = by_file.get(tid, [])
        for m, key in keys.items():
            top = sorted(idx, key=key)[:n]
            picked_in_yargen[m] += int(rows["in_yargen"][top].sum()) if top else 0
            found = Counter(t for i in top for t in rows["test"][i])
            for t, k_found in found.items():
                for k in TOPK:
                    if k_found >= k:
                        covered[m][k].add(t)
    n_test = len(test_family)
    table = {m: {"k%d" % k: round(100.0 * len(covered[m][k]) / max(n_test, 1), 1) for k in TOPK} for m in METHODS}
    gain = {m: {"k%d" % k: {"gained": len(covered[m][k] - covered["yargen"][k]),
                            "lost": len(covered["yargen"][k] - covered[m][k])} for k in TOPK}
            for m in METHODS if m != "yargen"}
    rule_strings = sum(n for n, _ in yargen.values())
    overlap = {m: round(100.0 * picked_in_yargen[m] / max(rule_strings, 1), 1) for m in keys}
    return table, gain, overlap, n_test


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train a DL string ranker and compare it with yarGen's choice")
    ap.add_argument("--data", required=True, help="Directory from yarml.build_string_ranking")
    ap.add_argument("--out", required=True, help="Output prefix, e.g. model\\string_ranker")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--max-train", type=int, default=800000, help="training rows per fold (random sample)")
    ap.add_argument("--embedding", type=int, default=48)
    ap.add_argument("--filters", type=int, default=128)
    ap.add_argument("--dense", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=200000, help="rows encoded at a time when scoring")
    ap.add_argument("--save", action="store_true", help="also train a final model on every family and save it")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    import tensorflow as tf
    tf.random.set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    rows = read_rows(os.path.join(args.data, "strings.tsv.gz"))
    yargen = read_yargen(os.path.join(args.data, "yargen.tsv"))
    with open(os.path.join(args.data, "families.json"), encoding="utf-8") as f:
        families = json.load(f)
    n = len(rows["string"])
    print("[+] %d candidate strings, %d train files with a yarGen rule (%.0fs)" % (n, len(yargen), time.time() - t0))
    static = static_context(rows["string"])
    fold = np.array([fold_of(fam, args.folds, args.seed) for fam in rows["family"]])
    labelled = np.array([len(families[fam]["train"]) >= 2 for fam in rows["family"]])
    print("[+] features done (%.0fs)" % (time.time() - t0))

    p = np.zeros(n, np.float32)
    test_hit = np.array([bool(t) for t in rows["test"]], np.int32)
    folds_out = []
    for k in range(args.folds):
        train_idx = np.flatnonzero(labelled & (fold != k))
        eval_idx = np.flatnonzero(fold == k)
        if not len(train_idx) or not len(eval_idx):
            continue
        model, used = fit(train_idx, rows, static, args, rng)
        p[eval_idx] = predict(model, eval_idx, rows, static, args)
        lab = eval_idx[labelled[eval_idx]]
        folds_out.append({
            "fold": k, "train_rows": used, "eval_rows": int(len(eval_idx)),
            "auc_held_out": round(auc(rows["held_out"][lab], p[lab]), 4),
            "auc_test_hit_model": round(auc(test_hit[eval_idx], p[eval_idx]), 4),
            "auc_test_hit_count": round(auc(test_hit[eval_idx], rows["count"][eval_idx]), 4),
            "auc_in_yargen_model": round(auc(rows["in_yargen"][eval_idx], p[eval_idx]), 4),
        })
        print("[+] fold %d/%d: %s (%.0fs)" % (k + 1, args.folds, folds_out[-1], time.time() - t0))
        del model
        tf.keras.backend.clear_session()

    table, gain, overlap, n_test = coverage(rows, p, yargen, families)
    metrics = {"rows": n, "test_files": n_test, "train_files_with_rule": len(yargen), "folds": folds_out,
               "coverage_pct": table, "vs_yargen": gain, "picked_strings_also_in_yargen_rule_pct": overlap,
               "params": {k: v for k, v in vars(args).items() if k not in ("data", "out")}}

    if args.save:
        model, used = fit(np.flatnonzero(labelled), rows, static, args, rng)
        model.save(args.out + ".h5")
        with open(args.out + ".json", "w", encoding="utf-8") as f:
            json.dump({"name": os.path.basename(args.out), "model": os.path.basename(args.out) + ".h5",
                       "max_len": MAX_LEN, "vocab": "chr - 0x1e, 0x1f..0x7e -> 1..96, other -> 97",
                       "context": CTX, "train_rows": used}, f, indent=2)
        metrics["saved"] = args.out + ".h5"
    metrics["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out + "_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("[=] test files covered by the N strings picked for a train file of their family (%d test files):" % n_test)
    print("    %-12s %s" % ("", "  ".join("%6s" % ("k>=%d" % k) for k in TOPK)))
    for m in METHODS:
        print("    %-12s %s" % (m, "  ".join("%5.1f%%" % table[m]["k%d" % k] for k in TOPK)))
    for m, g in gain.items():
        print("    %-12s vs yargen at k>=8: +%d / -%d test files" % (m, g["k8"]["gained"], g["k8"]["lost"]))
    print("[+] Metrics -> %s_metrics.json (%.0fs)" % (args.out, time.time() - t0))


if __name__ == "__main__":
    sys.exit(main())
