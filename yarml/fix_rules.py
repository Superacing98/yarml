"""Repair yarGen rule files broken by '*/' inside generated comments.

Older yarGen versions wrote decoded base64 / hex / reversed strings verbatim into
/* ... */ comments. When that text contains '*/' the comment ends early and
YARA fails (e.g. "unexpected end of file"). This rewrites those comments in place
(a .bak copy is kept) and checks that the file compiles.

    python -m yarml.fix_rules C:\\results\\run1\\baseline.yar
"""

import argparse
import re
import shutil
import sys

try:
    import yara
except ImportError:  # pragma: no cover
    yara = None

# ' /* <kind> '<text>' */' followed by another comment or the end of the line
COMMENT_RE = re.compile(
    r"/\* (base64 encoded string|hex encoded string|reversed goodware string) '(.*?)' \*/(?=\s*(?:/\*|$))")


def fix_line(line):
    def repl(m):
        return "/* %s '%s' */" % (m.group(1), m.group(2).replace("*/", "* /"))
    return COMMENT_RE.sub(repl, line)


def fix_file(path):
    with open(path, "r", encoding="utf-8", errors="surrogateescape", newline="") as f:
        lines = f.read().splitlines(keepends=True)
    changed = 0
    out = []
    for line in lines:
        body = line.rstrip("\r\n")
        eol = line[len(body):]
        new = fix_line(body)
        if new != body:
            changed += 1
        out.append(new + eol)
    if changed:
        shutil.copy2(path, path + ".bak")
        with open(path, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
            f.write("".join(out))
    return changed


def main(argv=None):
    p = argparse.ArgumentParser(description="Repair '*/' inside yarGen comments")
    p.add_argument("rules", nargs="+", help="YARA rule file(s)")
    args = p.parse_args(argv)
    status = 0
    for path in args.rules:
        changed = fix_file(path)
        print("[+] %s: %d line(s) repaired%s" % (path, changed, " (backup: %s.bak)" % path if changed else ""))
        if yara is None:
            print("[W] yara-python not installed, compile check skipped")
            continue
        try:
            yara.compile(filepath=path)
            print("[+] %s compiles" % path)
        except yara.SyntaxError as e:
            print("[E] %s still does not compile: %s" % (path, e))
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
