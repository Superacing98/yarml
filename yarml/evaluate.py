"""Evaluate YARA rules: true positives on malware, false positives on goodware.

Malware is given as a directory whose first-level sub-folders are families:

    corpus/
      emotet/  <samples>
      qakbot/  <samples>

A file directly inside the corpus root gets the family "unknown".

Every yarGen rule stores the SHA256 of its source samples in meta hash1..hashN.
When the family of those samples is known (training set), a rule is assigned to
one or more families and a hit is classified as:

    own-family hit   : rule of family F matches a sample of family F  (true positive)
    cross-family hit : rule of family G matches a sample of family F  (reported apart)

Any hit on a goodware file is a false positive.

Standalone usage:
    python -m yarml.evaluate -r rules.yar -m corpus/ -g C:\\goodware [--train-corpus train/] [-o report.json]
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Iterable, List, Optional, Set

try:
    import yara
except ImportError:  # pragma: no cover - checked at runtime
    yara = None

HASH_META = re.compile(r"^hash\d+$")
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
UNKNOWN_FAMILY = "unknown"


# --------------------------------------------------------------------- files
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_files(root: str, max_size: int = 0) -> Iterable[str]:
    for dirpath, _, names in os.walk(root):
        for name in names:
            path = os.path.join(dirpath, name)
            try:
                if not os.path.isfile(path):
                    continue
                if max_size and os.path.getsize(path) > max_size:
                    continue
            except OSError:
                continue
            yield path


def family_of(path: str, corpus_root: str) -> str:
    rel = os.path.relpath(path, corpus_root)
    parts = rel.split(os.sep)
    return parts[0] if len(parts) > 1 else UNKNOWN_FAMILY


def collect_corpus(corpus_root: str, max_size: int = 0) -> Dict[str, str]:
    """path -> family"""
    return {p: family_of(p, corpus_root) for p in iter_files(corpus_root, max_size)}


def hash_families(files: Dict[str, str]) -> Dict[str, str]:
    """sha256 -> family for a {path: family} mapping."""
    return {sha256_file(p): fam for p, fam in files.items()}


# --------------------------------------------------------------------- rules
def compile_rules(rules_path: str):
    if yara is None:
        raise SystemExit("[E] yara-python is not installed: pip install yara-python")
    return yara.compile(filepath=rules_path)


def rule_families(rules, hash_to_family: Dict[str, str]) -> Dict[str, Set[str]]:
    """rule identifier -> set of families of its source samples (may be empty)."""
    result = {}
    for rule in rules:
        fams = set()
        for key, value in rule.meta.items():
            if HASH_META.match(key) and isinstance(value, str) and SHA256_RE.match(value):
                fam = hash_to_family.get(value.lower())
                if fam:
                    fams.add(fam)
        result[rule.identifier] = fams
    return result


def rule_source_count(rules) -> Dict[str, int]:
    out = {}
    for rule in rules:
        out[rule.identifier] = sum(1 for k in rule.meta if HASH_META.match(k))
    return out


# ---------------------------------------------------------------------- scan
def default_threads() -> int:
    return max(1, min(8, os.cpu_count() or 1))


def _match(rules, path, timeout):
    try:
        return [m.rule for m in rules.match(path, timeout=timeout)]
    except yara.Error:
        return None


def scan(rules, paths: Iterable[str], timeout: int = 60, progress: str = "",
         threads: int = 1) -> Dict[str, List[str]]:
    """path -> list of matching rule identifiers. Unreadable files map to None.

    yara-python releases the GIL while scanning and compiled rules can be shared by
    threads, so threads > 1 scans files in parallel (same results, in input order)."""
    paths = list(paths)
    t0 = time.time()

    def report(i):
        if progress and (i % 500 == 0 or i == len(paths)):
            print("[+] %s: scanned %d/%d files (%.0fs)" % (progress, i, len(paths), time.time() - t0))

    if threads <= 1 or len(paths) < 2:
        results = {}
        for i, path in enumerate(paths, 1):
            results[path] = _match(rules, path, timeout)
            report(i)
        return results

    found = {}
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = {pool.submit(_match, rules, path, timeout): path for path in paths}
        for i, fut in enumerate(as_completed(futures), 1):
            found[futures[fut]] = fut.result()
            report(i)
    return {path: found[path] for path in paths}


# ------------------------------------------------------------------ evaluate
def evaluate(rules_path: str,
             malware: Dict[str, str],
             goodware: List[str],
             train_hash_family: Optional[Dict[str, str]] = None,
             timeout: int = 60,
             verbose: bool = True,
             threads: int = 1) -> dict:
    rules = compile_rules(rules_path)
    rule_ids = [r.identifier for r in rules]
    sources = rule_source_count(rules)
    fams_by_rule = rule_families(rules, train_hash_family or {})
    family_aware = bool(train_hash_family)

    mal_hits = scan(rules, malware.keys(), timeout, "malware" if verbose else "", threads)
    good_hits = scan(rules, goodware, timeout, "goodware" if verbose else "", threads)

    # ---- per family
    per_family = defaultdict(lambda: {"samples": 0, "detected_any": 0, "detected_own": 0,
                                      "cross_only": 0, "errors": 0})
    per_rule = {rid: {"tp_own": 0, "tp_cross": 0, "fp": 0, "families": sorted(fams_by_rule[rid]),
                      "sources": sources[rid], "super": sources[rid] > 1} for rid in rule_ids}

    for path, fam in malware.items():
        stats = per_family[fam]
        stats["samples"] += 1
        hits = mal_hits[path]
        if hits is None:
            stats["errors"] += 1
            continue
        own = False
        for rid in hits:
            if fam in fams_by_rule[rid]:
                per_rule[rid]["tp_own"] += 1
                own = True
            else:
                per_rule[rid]["tp_cross"] += 1
        if hits:
            stats["detected_any"] += 1
            if own:
                stats["detected_own"] += 1
            elif family_aware:
                stats["cross_only"] += 1

    fp_files = []
    good_errors = 0
    for path, hits in good_hits.items():
        if hits is None:
            good_errors += 1
            continue
        if hits:
            fp_files.append({"file": path, "rules": hits})
            for rid in hits:
                per_rule[rid]["fp"] += 1

    # ---- totals
    n_mal = sum(s["samples"] - s["errors"] for s in per_family.values())
    n_good = len(goodware) - good_errors
    det_any = sum(s["detected_any"] for s in per_family.values())
    det_own = sum(s["detected_own"] for s in per_family.values())
    fam_recalls = [s["detected_own" if family_aware else "detected_any"] / (s["samples"] - s["errors"])
                   for s in per_family.values() if s["samples"] - s["errors"] > 0]

    summary = {
        "rules_file": os.path.abspath(rules_path),
        "rules": len(rule_ids),
        "super_rules": sum(1 for r in per_rule.values() if r["super"]),
        "family_aware": family_aware,
        "malware_files": n_mal,
        "goodware_files": n_good,
        "detection_rate_any": _ratio(det_any, n_mal),
        "detection_rate_own_family": _ratio(det_own, n_mal) if family_aware else None,
        "macro_family_recall": _ratio(sum(fam_recalls), len(fam_recalls)),
        "fp_files": len(fp_files),
        "fp_rate": _ratio(len(fp_files), n_good),
        "rules_with_fp": sum(1 for r in per_rule.values() if r["fp"] > 0),
        "rules_never_matching_malware": sum(1 for r in per_rule.values()
                                            if r["tp_own"] == 0 and r["tp_cross"] == 0),
        "scan_errors": {"malware": sum(s["errors"] for s in per_family.values()), "goodware": good_errors},
    }
    for s in per_family.values():
        valid = s["samples"] - s["errors"]
        s["recall_any"] = _ratio(s["detected_any"], valid)
        s["recall_own"] = _ratio(s["detected_own"], valid) if family_aware else None

    # every malware file with the rules that hit it: lets rule filters be evaluated
    # offline (detection after dropping rules) without scanning again
    malware_hits = [{"file": path, "family": fam, "rules": mal_hits[path]} for path, fam in malware.items()]
    return {"summary": summary, "per_family": dict(per_family), "per_rule": per_rule, "fp_files": fp_files,
            "malware_hits": malware_hits}


def _ratio(a, b):
    return round(a / b, 4) if b else None


def format_summary(name: str, s: dict) -> str:
    def pct(v):
        return "-" if v is None else "%.1f%%" % (100 * v)
    lines = [
        "== %s ==" % name,
        "  rules: %d (super: %d)" % (s["rules"], s["super_rules"]),
        "  malware: %d files  detection any: %s  own family: %s  macro family recall: %s" % (
            s["malware_files"], pct(s["detection_rate_any"]), pct(s["detection_rate_own_family"]),
            pct(s["macro_family_recall"])),
        "  goodware: %d files  FP files: %d (%s)  rules with FP: %d" % (
            s["goodware_files"], s["fp_files"], pct(s["fp_rate"]), s["rules_with_fp"]),
        "  rules that never match malware: %d" % s["rules_never_matching_malware"],
    ]
    errors = s["scan_errors"]
    if errors["malware"] or errors["goodware"]:
        lines.append("  unreadable files (excluded): malware %d, goodware %d" % (
            errors["malware"], errors["goodware"]))
    return "\n".join(lines)


# ----------------------------------------------------------------------- cli
def main(argv=None):
    p = argparse.ArgumentParser(description="Evaluate YARA rules (TP on malware, FP on goodware)")
    p.add_argument("-r", "--rules", required=True, help="YARA rule file")
    p.add_argument("-m", "--malware", required=True, help="Malware corpus (sub-folders = families)")
    p.add_argument("-g", "--goodware", action="append", default=[], help="Goodware dir (repeatable)")
    p.add_argument("--goodware-split", help="JSON from yarml.goodware_split: add its 'eval' half")
    p.add_argument("--train-corpus", help="Corpus the rules were generated from, to map rules to families")
    p.add_argument("--max-size", type=int, default=20, help="Skip files larger than N MB (default 20)")
    p.add_argument("--timeout", type=int, default=60, help="YARA timeout per file in seconds")
    p.add_argument("--threads", type=int, default=default_threads(),
                   help="Files scanned in parallel (default: CPU count, max 8)")
    p.add_argument("-o", "--output", help="Write the full report as JSON")
    args = p.parse_args(argv)

    max_size = args.max_size * 1024 * 1024
    malware = collect_corpus(args.malware, max_size)
    goodware = [f for g in args.goodware for f in iter_files(g, max_size)]
    if args.goodware_split:
        from .goodware_split import load_eval_files
        goodware += load_eval_files(args.goodware_split, max_size)
    train_map = None
    if args.train_corpus:
        train_map = hash_families(collect_corpus(args.train_corpus, max_size))

    report = evaluate(args.rules, malware, goodware, train_map, args.timeout, threads=args.threads)
    print(format_summary(os.path.basename(args.rules), report["summary"]))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print("[+] Report written to %s" % args.output)


if __name__ == "__main__":
    sys.exit(main())
