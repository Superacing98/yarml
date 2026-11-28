"""Train the yarML string scorer (v3) on a dataset from yarml.build_string_dataset.

Same architecture as v2 (char-level CNN), so yarGen --ml and the numpy engine run
it unchanged; only the training data differ. The tokenizer is fitted on the new
data and keeps upper/lower case (v2 lower-cased every string).

    python -m yarml.train_string_scorer --data C:\\dataset_v3 --out model\\string_scorer_v3

Writes <out>.h5, <out>_tokenizer.json, <out>.json (the bundle for --ml-model) and
<out>_metrics.json. The saved model is reloaded with the numpy engine and checked
against Keras before the bundle is written.
"""

import argparse
import gzip
import json
import os
import sys
import time
from collections import Counter

import numpy as np

from .numpy_model import CharTokenizer, NumpySequential, pad_sequences

OOV = "<UNK>"
# Strings to eyeball: generic runtime strings (want low) and typical malware ones
PROBES = [
    " Type Descriptor'", "network reset", "host unreachable", "<>9__8_0", "kernel32.dll",
    "GetProcAddress", "Microsoft Visual C++ Runtime Library", "mscoree.dll",
    "\\\\\\\\.\\\\Pipe\\\\TerminalServer\\\\SystemExecSrvr\\\\%d",
    "ERROR: CreateProcessAsUser() error=%d, session=%d",
    "http://109.248.148.42/agr-enum/progress-inform/cube.php?res=",
    "cmd.exe /c vssadmin delete shadows /all /quiet", "Your files have been encrypted",
    "AmmyyServer.exe", "%AppData%\\\\Platform\\\\",
]


def read_tsv(path, limit=0, seed=0):
    labels, kinds, strings = [], [], []
    with gzip.open(path, "rt", encoding="utf-8", errors="surrogateescape", newline="\n") as f:
        next(f)
        for line in f:
            label, kind, s = line.rstrip("\n").split("\t", 2)
            labels.append(int(label))
            kinds.append(kind)
            strings.append(s)
    labels, kinds = np.array(labels, np.float32), np.array(kinds)
    if limit and len(strings) > limit:
        idx = np.sort(np.random.default_rng(seed).choice(len(strings), limit, replace=False))
        strings = [strings[i] for i in idx]
        labels, kinds = labels[idx], kinds[idx]
    return strings, labels, kinds


def fit_tokenizer(strings):
    """Keras Tokenizer JSON (char_level, case kept), readable by CharTokenizer and
    tf.keras tokenizer_from_json."""
    counts = Counter()
    for s in strings:
        counts.update(s)
    chars = [c for c, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    word_index = {OOV: 1}
    for i, c in enumerate(chars, 2):
        word_index[c] = i
    index_word = {str(i): c for c, i in word_index.items()}
    config = {
        "num_words": None, "filters": "", "lower": False, "split": " ", "char_level": True,
        "oov_token": OOV, "document_count": len(strings),
        "word_counts": json.dumps(dict(counts)), "word_docs": json.dumps({}),
        "index_docs": json.dumps({}), "index_word": json.dumps(index_word),
        "word_index": json.dumps(word_index),
    }
    return {"class_name": "Tokenizer", "config": config}


def auc(y, p):
    """ROC AUC (rank based, ties averaged)."""
    y = np.asarray(y)
    pos, neg = (y == 1).sum(), (y == 0).sum()
    if not pos or not neg:
        return None
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    sp = np.asarray(p)[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def report(name, y, kinds, p):
    out = {"auc": auc(y, p)}
    pos = kinds == "family"
    for k in sorted(set(kinds) - {"family"}):
        m = pos | (kinds == k)
        out["auc_vs_" + k] = auc(y[m], p[m])
    out["mean_prob"] = {k: round(float(p[kinds == k].mean()), 3) for k in sorted(set(kinds))}
    print("[=] %s: %s" % (name, json.dumps(out)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the v3 string scorer")
    ap.add_argument("--data", required=True, help="Folder with train.tsv.gz / val.tsv.gz")
    ap.add_argument("--out", required=True, help="Output path without extension, e.g. model\\string_scorer_v3")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--embedding", type=int, default=128)
    ap.add_argument("--filters", type=int, default=256)
    ap.add_argument("--dense", type=int, default=256)
    ap.add_argument("--max-train", type=int, default=1_500_000, help="subsample train rows (0 = all)")
    ap.add_argument("--compare", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                      "model", "string_scorer_cnn_v2_16GB.json"),
                    help="bundle to score on the same validation set ('' to skip)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import keras
    keras.utils.set_random_seed(args.seed)
    t0 = time.time()

    tr_s, tr_y, tr_k = read_tsv(os.path.join(args.data, "train.tsv.gz"), args.max_train, args.seed)
    va_s, va_y, va_k = read_tsv(os.path.join(args.data, "val.tsv.gz"))
    print("[+] train %d rows (%d positive), val %d rows (%d positive)" % (
        len(tr_s), tr_y.sum(), len(va_s), va_y.sum()))

    tok_data = fit_tokenizer(tr_s)
    tok = CharTokenizer(tok_data)
    vocab = max(tok.word_index.values()) + 1

    def encode(strings):
        return pad_sequences(tok.texts_to_sequences(strings), maxlen=args.max_len,
                             padding="post", truncating="post").astype(np.int32)
    Xtr, Xva = encode(tr_s), encode(va_s)

    model = keras.Sequential([
        keras.Input(shape=(args.max_len,)),
        keras.layers.Embedding(vocab, args.embedding),
        keras.layers.Conv1D(args.filters, 5, activation="relu"),
        keras.layers.GlobalMaxPooling1D(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(args.dense, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=[keras.metrics.AUC(name="auc")])
    pos_w = float((tr_y == 0).sum()) / max(float(tr_y.sum()), 1.0)
    print("[+] vocab %d, class weight for positives %.2f" % (vocab, pos_w))
    model.fit(Xtr, tr_y, validation_data=(Xva, va_y), epochs=args.epochs, batch_size=args.batch,
              class_weight={0: 1.0, 1: pos_w}, verbose=1 if sys.stdout.isatty() else 2,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=1,
                                                       restore_best_weights=True)])

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.basename(args.out)
    h5_path, tok_path = args.out + ".h5", args.out + "_tokenizer.json"
    model.save(h5_path)
    with open(tok_path, "w", encoding="utf-8") as f:
        json.dump(tok_data, f)

    # the numpy engine (used by yarGen) must give the same probabilities as Keras
    check = Xva[:4000]
    ref = model.predict(check, batch_size=1024, verbose=0).ravel()
    got = NumpySequential(h5_path).predict(check).ravel()
    diff = float(np.abs(ref - got).max())
    print("[+] numpy engine vs Keras: max abs diff %.2e" % diff)
    if diff > 1e-3:
        raise SystemExit("[E] the numpy engine does not reproduce the model (diff %.2e)" % diff)

    bundle = {
        "name": base, "model": base + ".h5", "tokenizer": base + "_tokenizer.json",
        "char_level": True, "max_len": args.max_len, "padding": "post", "truncating": "post",
        "description": "Char-level CNN trained by yarml.train_string_scorer on %s" % os.path.abspath(args.data),
    }
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    # ---- metrics on validation families (never seen in training)
    from .string_scorer import StringScorer
    metrics = {"params": vars(args), "train_rows": len(tr_s), "val_rows": len(va_s), "numpy_diff": diff}
    scorer = StringScorer(args.out + ".json", engine="numpy")
    p_new = np.array(scorer.predict(va_s))
    metrics["val"] = report("new model, validation", va_y, va_k, p_new)
    metrics["probes"] = dict(zip(PROBES, [round(v, 3) for v in scorer.predict(PROBES)]))
    if args.compare and os.path.isfile(args.compare):
        old = StringScorer(args.compare, engine="numpy")
        metrics["val_compare"] = report("old model (%s), same validation" % old.name, va_y, va_k,
                                        np.array(old.predict(va_s)))
        metrics["probes_compare"] = dict(zip(PROBES, [round(v, 3) for v in old.predict(PROBES)]))
    for s in PROBES:
        print("    %-62s new %.3f%s" % (s[:62], metrics["probes"][s],
                                         "  old %.3f" % metrics["probes_compare"][s] if "probes_compare" in metrics else ""))
    metrics["seconds"] = round(time.time() - t0, 1)
    with open(args.out + "_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("[+] Bundle: %s.json  (use: --ml-model %s.json)  %.0fs" % (args.out, args.out, time.time() - t0))


if __name__ == "__main__":
    sys.exit(main())
