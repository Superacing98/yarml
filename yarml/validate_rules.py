"""Drop the YARA rules that match goodware before they are used.

yarGen keeps goodware strings out of its rules with string databases, but a rule
can still match goodware with a combination of strings that are each rare in it.
Generic super rules (MSVC RTTI names, C++ runtime messages, .NET compiler names)
cause most of the false positives. Scanning the rules on goodware and dropping
the ones that match removes them: in run7, rules validated on one half of the
evaluation goodware had 17 FP files on the other half instead of 370, while
own-family detection went from 67.0% to 66.5%.

The validation goodware must not be the goodware that measures false positives,
or every FP is removed by construction. With a goodware split
(yarml.goodware_split) it is the database half ("db_unique"), never "eval".

    python -m yarml.validate_rules -r rules.yar --goodware-split results\\goodware_split.json
    python -m yarml.validate_rules -r rules.yar -g D:\\validation_goodware -o rules_validated.yar

Writes the rules that pass to -o (default <rules>_validated.yar; the text of
every kept rule is unchanged) and <-o without .yar>.validation.json with the
dropped rules, how many validation files each one matched and a few examples.
"""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

from . import evaluate as ev
from .goodware_split import load_split_files

RULE_START = re.compile(r"^(?:private |global )*rule\s+(\w+)")
EXAMPLES = 5


def split_rules(text):
    """-> [(rule name or None, chunk)]: the chunks joined give back the text. A
    rule chunk runs from its 'rule NAME' line to the first line that is only '}'
    (the layout yarGen writes); anything else (imports, comments) is a None chunk."""
    chunks, other, current, name = [], [], [], None
    for line in text.splitlines(keepends=True):
        if name is None:
            m = RULE_START.match(line)
            if m:
                if other:
                    chunks.append((None, "".join(other)))
                    other = []
                name, current = m.group(1), [line]
                if line.rstrip().endswith("}") and line.count("{") == line.count("}"):  # one-line rule
                    chunks.append((name, "".join(current)))
                    name = None
            else:
                other.append(line)
        else:
            current.append(line)
            if line.rstrip() == "}":
                chunks.append((name, "".join(current)))
                name = None
    if name is not None:
        raise ValueError("rule %s has no closing '}' line" % name)
    if other:
        chunks.append((None, "".join(other)))
    return chunks


def validation_files(goodware_dirs=(), split_path=None, max_size=0):
    files = [f for g in goodware_dirs for f in ev.iter_files(g, max_size)]
    if split_path:
        files += load_split_files(split_path, "db_unique", max_size)
    return files


def validate(rules_path, out_path, files, max_hits=0, timeout=60, threads=1, verbose=True):
    """Scan `rules_path` on `files`, write the rules matching at most `max_hits`
    files to `out_path`. -> (info dict, set of dropped rule names)"""
    t0 = time.time()
    rules = ev.compile_rules(rules_path)
    rule_ids = [r.identifier for r in rules]
    hits = ev.scan(rules, files, timeout, "validation" if verbose else "", threads)

    count, examples, errors = Counter(), defaultdict(list), 0
    for path, matched in hits.items():
        if matched is None:
            errors += 1
            continue
        for r in matched:
            count[r] += 1
            if len(examples[r]) < EXAMPLES:
                examples[r].append(path)
    drop = {r for r, n in count.items() if n > max_hits}

    with open(rules_path, encoding="utf-8", errors="surrogateescape") as f:
        chunks = split_rules(f.read())
    found = [n for n, _ in chunks if n]
    if sorted(found) != sorted(rule_ids):
        raise ValueError("%s: found %d rules in the text but YARA compiled %d; unexpected layout"
                         % (rules_path, len(found), len(rule_ids)))
    with open(out_path, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
        f.write("".join(c for n, c in chunks if n not in drop))
    kept = ev.compile_rules(out_path)  # also checks that the file still compiles
    n_kept = sum(1 for _ in kept)

    info = {
        "rules_file": os.path.abspath(rules_path), "validated_file": os.path.abspath(out_path),
        "validation_files": len(files), "scan_errors": errors, "max_hits": max_hits,
        "rules": len(rule_ids), "dropped": len(drop), "kept": n_kept,
        "dropped_super": sum(1 for r in rules if r.identifier in drop
                             and sum(1 for k in r.meta if ev.HASH_META.match(k)) > 1),
        "seconds": round(time.time() - t0, 1),
        "dropped_rules": {r: {"files": count[r], "examples": examples[r]}
                          for r in sorted(drop, key=lambda r: (-count[r], r))},
    }
    with open(os.path.splitext(out_path)[0] + ".validation.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    return info, drop


def main(argv=None):
    ap = argparse.ArgumentParser(description="Drop the YARA rules that match validation goodware")
    ap.add_argument("-r", "--rules", required=True, help="YARA rule file (e.g. from yarGen)")
    ap.add_argument("-o", "--out", help="Output rule file (default <rules>_validated.yar)")
    ap.add_argument("-g", "--goodware", action="append", default=[], help="Validation goodware dir (repeatable)")
    ap.add_argument("--goodware-split", help="JSON from yarml.goodware_split: validate on its 'db_unique' half")
    ap.add_argument("--max-hits", type=int, default=0,
                    help="Keep rules matching at most K validation files (default 0)")
    ap.add_argument("--max-size", type=int, default=10, help="Skip files larger than N MB (default 10)")
    ap.add_argument("--timeout", type=int, default=60, help="YARA timeout per file in seconds")
    ap.add_argument("--threads", type=int, default=ev.default_threads(),
                    help="Files scanned in parallel (default: CPU count, max 8)")
    args = ap.parse_args(argv)

    files = validation_files(args.goodware, args.goodware_split, args.max_size << 20)
    if not files:
        raise SystemExit("[E] no validation goodware: give -g and/or --goodware-split")
    out = args.out or os.path.splitext(args.rules)[0] + "_validated.yar"
    print("[+] Validating %s on %d goodware files ..." % (args.rules, len(files)))
    info, _ = validate(args.rules, out, files, args.max_hits, args.timeout, args.threads)
    print("[+] %d rules: %d dropped (%d super rules), %d kept -> %s (%.0fs)" % (
        info["rules"], info["dropped"], info["dropped_super"], info["kept"], out, info["seconds"]))
    for r, d in list(info["dropped_rules"].items())[:10]:
        print("    %-60s %d files, e.g. %s" % (r[:60], d["files"], d["examples"][0]))


if __name__ == "__main__":
    sys.exit(main())
