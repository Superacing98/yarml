"""Compare yarGen configurations (baseline vs ML) on a held-out split.

    corpus/<family>/<samples>   malware, one sub-folder per family
    goodware dirs               files that must NOT match

Steps
  1. every family is split into train / test (seeded, by sorted sha256)
  2. the train files are hard-linked into <out>/train/<family>/ (no extra copy)
  3. yarGen is run once per configuration on <out>/train
  4. each rule set is evaluated on the test files (own-family TP) and on the
     goodware (FP); results go to <out>/report.json and <out>/report.md

Example
  python -m yarml.experiment --corpus D:\\corpus -g "C:\\Program Files" \\
      --config baseline --config ml:1.0 --config ml:0.5 --out eval_results\\run1

With a goodware database built from part of the goodware (yarml.build_opcode_db),
pass --goodware-split instead of -g so that FP are counted on the other part only.

With --validate every rule set is also scanned on validation goodware (the
database half of --goodware-split and/or --validate-goodware dirs, never the
files that measure FP), the rules that match are dropped (yarml.validate_rules)
and the rest is reported as <config>_validated. Its results come from the same
scans as the full rule set, so it costs one extra scan of the validation files.

A configuration is "baseline" or "ml:<weight>", optionally followed by extra
yarGen arguments after a '|', e.g. "ml:1.0|--opcodes -x 35" or
"ml:1.0|--ml-mode signed --ml-model model\\string_scorer_v3.json".
"""

import argparse
import datetime
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import time

from . import evaluate as ev
from . import validate_rules as vr
from .goodware_split import load_eval_files

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_YARGEN = os.path.join(PROJECT_ROOT, "yarGen.py")


# --------------------------------------------------------------------- split
def split_corpus(files, test_ratio, seed, min_family_size):
    """files: {path: family} -> (train, test, skipped_families)"""
    by_family = {}
    for path, fam in files.items():
        by_family.setdefault(fam, []).append(path)

    rng = random.Random(seed)
    train, test, skipped = {}, {}, {}
    for fam in sorted(by_family):
        paths = by_family[fam]
        if len(paths) < min_family_size:
            skipped[fam] = len(paths)
            continue
        keyed = sorted((ev.sha256_file(p), p) for p in paths)  # stable order, independent of names
        rng.shuffle(keyed)
        n_test = max(1, int(round(len(keyed) * test_ratio)))
        n_test = min(n_test, len(keyed) - 1)  # keep at least one training sample
        for i, (_, p) in enumerate(keyed):
            (test if i < n_test else train)[p] = fam
    return train, test, skipped


def link_train_set(train, train_dir):
    if os.path.exists(train_dir):
        shutil.rmtree(train_dir)
    for path, fam in train.items():
        dst_dir = os.path.join(train_dir, fam)
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, os.path.basename(path))
        if os.path.exists(dst):  # same file name in one family
            root, ext = os.path.splitext(dst)
            dst = "%s_%s%s" % (root, ev.sha256_file(path)[:8], ext)
        try:
            os.link(path, dst)
        except OSError:
            shutil.copy2(path, dst)


# ------------------------------------------------------------------- configs
def parse_config(text):
    head, _, extra = text.partition("|")
    head = head.strip()
    args = shlex.split(extra.strip(), posix=False) if extra.strip() else []
    suffix = ""
    if args:
        suffix = "_" + re.sub(r"[^A-Za-z0-9.]+", "_", " ".join(args)).strip("_")
    if head == "baseline":
        return {"name": "baseline" + suffix, "args": args}
    if head.startswith("ml:"):
        weight = float(head[3:])
        return {"name": "ml_w%s%s" % (head[3:], suffix), "args": ["--ml", "--ml-weight", str(weight)] + args}
    raise SystemExit("[E] invalid --config '%s' (use baseline or ml:<weight>)" % text)


def run_yargen(python, yargen, train_dir, rules_out, args, log_path, cwd):
    cmd = [python, yargen, "-m", train_dir, "-o", rules_out, "--score"] + args
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        log.write("$ %s\n\n" % " ".join(cmd))
        log.flush()
        # unbuffered: the log is written line by line, so progress can be followed live.
        # fixed hash seed: yarGen iterates over sets, so without it the rules change
        # slightly from run to run and configs would not be compared on equal terms
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONHASHSEED="0")
        proc = subprocess.run(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=env)
    return proc.returncode, time.time() - t0, cmd


# -------------------------------------------------------------------- report
def write_markdown(path, meta, results, skipped):
    def pct(v):
        return "-" if v is None else "%.1f%%" % (100 * v)

    lines = ["# yarML evaluation", "",
             "- date: %s" % meta["date"],
             "- corpus: `%s` - families: %d - train files: %d - test files: %d" % (
                 meta["corpus"], meta["families"], meta["train_files"], meta["test_files"]),
             "- goodware: %s - files: %d" % (", ".join("`%s`" % g for g in meta["goodware"]),
                                              meta["goodware_files"]),
             "- split: test ratio %.2f, seed %d" % (meta["test_ratio"], meta["seed"]), ""]
    if meta.get("validation"):
        v = meta["validation"]
        lines[-1:-1] = ["- validation (`_validated` rows): rules matching more than %d of %d goodware files "
                        "(%s) are dropped" % (v["max_hits"], v["files"], ", ".join(v["goodware"]))]
    if skipped:
        lines += ["Families skipped (fewer than %d samples): %s" % (
            meta["min_family_size"], ", ".join("%s (%d)" % kv for kv in sorted(skipped.items()))), ""]

    lines += ["## Summary", "",
              "| config | rules | super | test detection (own family) | test detection (any) | "
              "macro family recall | FP files | FP rate | rules with FP |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name, res in results.items():
        if "error" in res:
            lines.append("| %s | %s, see `%s` | | | | | | | |" % (
                name, str(res["error"]).replace("|", "/"), res["log"]))
            continue
        s = res["summary"]
        lines.append("| %s | %d | %d | %s | %s | %s | %d | %s | %d |" % (
            name, s["rules"], s["super_rules"], pct(s["detection_rate_own_family"]),
            pct(s["detection_rate_any"]), pct(s["macro_family_recall"]), s["fp_files"],
            pct(s["fp_rate"]), s["rules_with_fp"]))

    ok = {n: r for n, r in results.items() if "error" not in r}
    if ok:
        families = sorted({f for r in ok.values() for f in r["per_family"]})
        lines += ["", "## Test recall per family (own-family rules)", "",
                  "| family | test files | " + " | ".join(ok) + " |",
                  "|---|---|" + "---|" * len(ok)]
        for fam in families:
            n = next((r["per_family"][fam]["samples"] for r in ok.values() if fam in r["per_family"]), 0)
            cells = [pct(r["per_family"].get(fam, {}).get("recall_own")) for r in ok.values()]
            lines.append("| %s | %d | %s |" % (fam, n, " | ".join(cells)))

        lines += ["", "## False positives", ""]
        for name, r in ok.items():
            lines.append("**%s**: %d files" % (name, len(r["fp_files"])))
            for fp in r["fp_files"][:20]:
                lines.append("- `%s` <- %s" % (fp["file"], ", ".join(fp["rules"][:5])))
            if len(r["fp_files"]) > 20:
                lines.append("- ... (%d more, see report.json)" % (len(r["fp_files"]) - 20))
            lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ----------------------------------------------------------------------- cli
def main(argv=None):
    p = argparse.ArgumentParser(description="Compare yarGen configurations on a held-out split")
    p.add_argument("--corpus", required=True, help="Malware corpus, one sub-folder per family")
    p.add_argument("-g", "--goodware", action="append", default=[], help="Goodware dir (repeatable)")
    p.add_argument("--goodware-split", help="JSON from yarml.goodware_split: FP are measured on its 'eval' "
                                            "half only (use it when a goodware DB was built from the other half)")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--config", action="append", default=None,
                   help="baseline | ml:<weight>, optional '|<extra yarGen args>' (repeatable). "
                        "Default: baseline and ml:1.0")
    p.add_argument("--yargen-args", default="", help="Extra arguments for every yarGen run")
    p.add_argument("--test-ratio", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-family-size", type=int, default=2)
    p.add_argument("--max-size", type=int, default=10, help="Skip files larger than N MB (default 10, as yarGen)")
    p.add_argument("--timeout", type=int, default=60, help="YARA timeout per file in seconds")
    p.add_argument("--threads", type=int, default=ev.default_threads(),
                   help="Files scanned in parallel during evaluation (default: CPU count, max 8)")
    p.add_argument("--yargen", default=DEFAULT_YARGEN, help="Path to yarGen.py")
    p.add_argument("--yargen-cwd", default=None,
                   help="Working dir for yarGen, must contain ./dbs (default: the yarGen.py folder)")
    p.add_argument("--python", default=sys.executable, help="Python used to run yarGen")
    p.add_argument("--reuse-rules", action="store_true",
                   help="Skip yarGen for a config whose <out>/<name>.yar already exists (same seed/corpus "
                        "give the same split, so the rules stay valid)")
    p.add_argument("--keep-train", action="store_true", help="Keep the hard-linked train set in <out>/train")
    p.add_argument("--validate", action="store_true",
                   help="Also report every config after dropping the rules that match validation goodware "
                        "(<config>_validated): the 'db_unique' half of --goodware-split and/or --validate-goodware")
    p.add_argument("--validate-goodware", action="append", default=[],
                   help="Validation goodware dir for --validate (repeatable)")
    p.add_argument("--validate-max-hits", type=int, default=0,
                   help="--validate keeps rules matching at most K validation files (default 0)")
    args = p.parse_args(argv)

    if not args.goodware and not args.goodware_split:
        raise SystemExit("[E] give the goodware with -g and/or --goodware-split")
    if args.validate and not args.goodware_split and not args.validate_goodware:
        raise SystemExit("[E] --validate needs --goodware-split (its db half) and/or --validate-goodware")
    if args.test_ratio <= 0 or args.test_ratio >= 1:
        raise SystemExit("[E] --test-ratio must be between 0 and 1")
    configs = [parse_config(c) for c in (args.config or ["baseline", "ml:1.0"])]
    names = [c["name"] for c in configs]
    if len(set(names)) != len(names):
        raise SystemExit("[E] duplicate configurations: %s" % ", ".join(names))
    common = shlex.split(args.yargen_args, posix=False) if args.yargen_args else []

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    max_size = args.max_size * 1024 * 1024
    yargen_cwd = os.path.abspath(args.yargen_cwd or os.path.dirname(os.path.abspath(args.yargen)))
    if not os.path.isdir(os.path.join(yargen_cwd, "dbs")):
        raise SystemExit("[E] %s has no dbs/ folder: run 'python yarGen.py --update' there first "
                         "or pass --yargen-cwd" % yargen_cwd)

    corpus_root = os.path.abspath(args.corpus)
    print("[+] Reading corpus %s ..." % corpus_root)
    if not os.path.isdir(corpus_root):
        raise SystemExit("[E] Corpus folder not found: %s" % corpus_root)
    for g in args.goodware + args.validate_goodware:
        if not os.path.isdir(g):
            raise SystemExit("[E] Goodware folder not found: %s" % os.path.abspath(g))
    corpus = ev.collect_corpus(corpus_root, max_size)
    train, test, skipped = split_corpus(corpus, args.test_ratio, args.seed, args.min_family_size)
    if not train or not test:
        all_files = sum(1 for _ in ev.iter_files(corpus_root))
        sizes = {}
        for fam in corpus.values():
            sizes[fam] = sizes.get(fam, 0) + 1
        msg = ["[E] Not enough samples to build a train/test split.",
               "    files found: %d, usable (<= %d MB): %d" % (all_files, args.max_size, len(corpus)),
               "    families (first-level sub-folders): %d" % len(sizes)]
        if sizes:
            top = sorted(sizes.items(), key=lambda kv: -kv[1])[:10]
            msg.append("    largest: " + ", ".join("%s=%d" % kv for kv in top))
        msg.append("    need at least one family with >= %d files (--min-family-size). Expected layout: "
                   "%s\\<family>\\<samples>" % (args.min_family_size, corpus_root))
        if all_files > len(corpus):
            msg.append("    %d files were skipped as larger than --max-size" % (all_files - len(corpus)))
        raise SystemExit("\n".join(msg))
    print("[+] Families: %d  train: %d  test: %d  skipped families: %d" % (
        len(set(train.values())), len(train), len(test), len(skipped)))

    goodware = [f for g in args.goodware for f in ev.iter_files(g, max_size)]
    if args.goodware_split:
        goodware += load_eval_files(args.goodware_split, max_size)
    print("[+] Goodware files: %d" % len(goodware))
    validation = []
    if args.validate:
        validation = vr.validation_files(args.validate_goodware, args.goodware_split, max_size)
        overlap = set(map(os.path.normcase, validation)) & set(map(os.path.normcase, goodware))
        if overlap:
            raise SystemExit("[E] %d validation goodware files are also used to measure FP (e.g. %s): "
                             "validate on other files" % (len(overlap), next(iter(overlap))))
        if not validation:
            raise SystemExit("[E] --validate: no validation goodware files found")
        print("[+] Validation goodware files: %d" % len(validation))

    train_hash_family = ev.hash_families(train)
    with open(os.path.join(out, "split.json"), "w", encoding="utf-8") as f:
        json.dump({"train": {ev.sha256_file(p): fam for p, fam in train.items()},
                   "test": {ev.sha256_file(p): fam for p, fam in test.items()},
                   "skipped_families": skipped}, f, indent=2)

    train_dir = os.path.join(out, "train")
    link_train_set(train, train_dir)

    results = {}
    try:
        for cfg in configs:
            name = cfg["name"]
            rules_path = os.path.join(out, "%s.yar" % name)
            log_path = os.path.join(out, "%s.yargen.log" % name)
            if args.reuse_rules and os.path.isfile(rules_path):
                print("[+] [%s] reusing existing %s (yarGen skipped)" % (name, rules_path))
                secs, cmd = None, None
            else:
                print("[+] [%s] running yarGen ... (log: %s)" % (name, log_path))
                code, secs, cmd = run_yargen(args.python, args.yargen, train_dir, rules_path,
                                             cfg["args"] + common, log_path, yargen_cwd)
                if code != 0 or not os.path.isfile(rules_path):
                    print("[E] [%s] yarGen failed with exit code %s" % (name, code))
                    results[name] = {"error": "yarGen exit code %s" % code, "log": log_path, "command": cmd}
                    continue
                print("[+] [%s] yarGen done in %.0fs, evaluating ..." % (name, secs))
            try:
                report, raw = ev.evaluate(rules_path, test, goodware, train_hash_family, args.timeout,
                                          threads=args.threads, keep_hits=True)
            except Exception as e:  # e.g. yara.SyntaxError: keep going with the other configs
                print("[E] [%s] evaluation failed: %s" % (name, e))
                if "SyntaxError" in type(e).__name__:
                    print("    try: python -m yarml.fix_rules \"%s\"  and rerun with --reuse-rules" % rules_path)
                results[name] = {"error": "evaluation failed: %s" % e, "log": log_path, "command": cmd}
                continue
            report["yargen_seconds"] = round(secs, 1) if secs is not None else None
            report["command"] = cmd
            results[name] = report
            print(ev.format_summary(name, report["summary"]))
            if validation:
                vname = name + "_validated"
                vpath = os.path.join(out, "%s.yar" % vname)
                print("[+] [%s] validating the rules on %d goodware files ..." % (name, len(validation)))
                try:
                    info, drop = vr.validate(rules_path, vpath, validation, args.validate_max_hits,
                                             args.timeout, args.threads)
                except Exception as e:  # keep going with the other configs
                    print("[E] [%s] validation failed: %s" % (name, e))
                    results[vname] = {"error": "validation failed: %s" % e, "log": log_path, "command": cmd}
                    continue
                vreport = ev.subset_report(raw, [r for r in raw["rule_ids"] if r not in drop], vpath,
                                           test, goodware)
                vreport["validation"] = {k: v for k, v in info.items() if k != "dropped_rules"}
                vreport["yargen_seconds"], vreport["command"] = report["yargen_seconds"], cmd
                results[vname] = vreport
                print("[+] [%s] %d rules dropped (%d super), %d kept (%.0fs)" % (
                    name, info["dropped"], info["dropped_super"], info["kept"], info["seconds"]))
                print(ev.format_summary(vname, vreport["summary"]))
            del raw
    finally:
        if not args.keep_train:
            shutil.rmtree(train_dir, ignore_errors=True)

    meta = {"date": datetime.datetime.now().isoformat(timespec="seconds"),
            "corpus": os.path.abspath(args.corpus),
            "goodware": [os.path.abspath(g) for g in args.goodware] +
                        (["eval half of %s" % os.path.abspath(args.goodware_split)] if args.goodware_split else []),
            "families": len(set(train.values())), "train_files": len(train), "test_files": len(test),
            "goodware_files": len(goodware), "test_ratio": args.test_ratio, "seed": args.seed,
            "min_family_size": args.min_family_size, "configs": configs, "yargen_args": common}
    if validation:
        meta["validation"] = {"goodware": [os.path.abspath(g) for g in args.validate_goodware] +
                                          (["db half of %s" % os.path.abspath(args.goodware_split)]
                                           if args.goodware_split else []),
                              "files": len(validation), "max_hits": args.validate_max_hits}
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "skipped_families": skipped, "results": results}, f, indent=2)
    write_markdown(os.path.join(out, "report.md"), meta, results, skipped)
    print("[+] Report: %s" % os.path.join(out, "report.md"))


if __name__ == "__main__":
    sys.exit(main())
