"""Repair yarGen rule files broken by text inside generated comments.

Older yarGen versions wrote decoded base64 / hex / reversed strings verbatim into
/* ... */ comments. That text can contain '*/' (the comment ends early) or NUL
bytes (YARA stops reading at a NUL): both give errors such as "unexpected end of
file". Raw control bytes left inside rule strings (e.g. 0x1f) are written as
\\xNN escapes. The file is rewritten in place (a .bak copy is kept) and compiled.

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


CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def fix_line(line):
    """Repair one line (given without its line ending)."""
    def repl(m):
        text = CONTROL_CHARS_RE.sub("", m.group(2)).replace("*/", "* /")
        return "/* %s '%s' */" % (m.group(1), text)
    line = COMMENT_RE.sub(repl, line)
    # control bytes still present are inside rule strings: write them as \xNN
    return CONTROL_CHARS_RE.sub(lambda m: "\\x%02x" % ord(m.group()), line)


YARA_MAX_IDENTIFIER = 128
MAX_DESCRIPTION = 1000
RULE_RE = re.compile(r"^((?:private |global )*rule )(\w+)(.*)$")
DESCRIPTION_RE = re.compile(r'^(\s+description = ")(.*)("\s*)$')


def shorten_description(value):
    """Super-rule descriptions list every file; cut the list at a ', ' boundary."""
    head, sep, files = value.partition(" - from files ")
    if not sep:
        cut = value[:MAX_DESCRIPTION]
        return cut.rstrip("\\")  # never leave a dangling escape
    names = files.split(", ")
    shown = []
    for name in names:
        if len(", ".join(shown + [name])) > MAX_DESCRIPTION:
            break
        shown.append(name)
    return "%s%s%s ... (+%d more files)" % (head, sep, ", ".join(shown), len(names) - len(shown))


def fix_text(text):
    """-> (fixed text, number of changed lines)"""
    # split on \n only: str.splitlines() also breaks on 0x1c-0x1e, found in strings
    lines = text.split("\n")
    taken = set()
    for line in lines:
        m = RULE_RE.match(line.rstrip("\r"))
        if m:
            taken.add(m.group(2))
    out, changed, renamed = [], 0, 0
    for line in lines:
        body = line[:-1] if line.endswith("\r") else line
        new = fix_line(body)
        m = RULE_RE.match(new)
        if m and len(m.group(2)) > YARA_MAX_IDENTIFIER:  # YARA limit: 128 characters
            renamed += 1
            while True:
                suffix = "_r%d" % renamed
                name = m.group(2)[:YARA_MAX_IDENTIFIER - len(suffix)] + suffix
                if name not in taken:
                    break
                renamed += 1
            taken.add(name)
            new = m.group(1) + name + m.group(3)
        m = DESCRIPTION_RE.match(new)
        if m and len(m.group(2)) > MAX_DESCRIPTION:  # YARA strings: ~8 KB max
            new = m.group(1) + shorten_description(m.group(2)) + m.group(3)
        if new != body:
            changed += 1
        out.append(new + line[len(body):])
    return "\n".join(out), changed


def fix_file(path):
    with open(path, "r", encoding="utf-8", errors="surrogateescape", newline="") as f:
        text, changed = fix_text(f.read())
    if changed:
        shutil.copy2(path, path + ".bak")
        with open(path, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
            f.write(text)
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
