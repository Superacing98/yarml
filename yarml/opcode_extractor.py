"""Opcode patterns for YARA from x86/x64 PE code, disassembled with Capstone.

yarGen's own --opcodes feature takes the first 16 raw bytes after every run of
zero bytes in the entry point section. Raw bytes carry addresses and offsets
that change with every build, so they rarely match another sample of the same
family. Here the executable sections are disassembled and every window of
`window` consecutive instructions becomes a YARA hex string where the bytes
that depend on the build are wildcards:

    8B 45 08  E8 ?? ?? ?? ??  85 C0  74 ??  A1 ?? ?? ?? ??  ...

masked: relative branch/call targets, 4-byte displacements (absolute and
RIP-relative addresses), immediates of 4+ bytes that point inside the image.
Kept: opcodes, registers, small displacements (stack offsets), constants.

Windows never cross a ret, an unconditional jmp, int3 padding or bytes that do
not disassemble. To keep the goodware database small, only the windows whose
hash is divisible by `sample` are kept. The choice depends only on the window
content, so the same code yields the same windows in every file.

The architecture is taken from the OptionalHeader magic (PE32 / PE32+), not
from FileHeader.Machine, which MOTIF samples have zeroed.

    python -m yarml.opcode_extractor some.dll [--window 6 --sample 8]
"""

import argparse
import hashlib
import struct
import sys
from typing import List, NamedTuple, Optional

import capstone

DEFAULT_WINDOW = 6       # instructions per pattern
DEFAULT_SAMPLE = 8       # keep 1 window in N (content-defined)
DEFAULT_MAX_CODE = 4 << 20   # bytes of code disassembled per file
MIN_FIXED = 10           # non-wildcard bytes per pattern
MIN_ATOM = 4             # longest run of fixed bytes (YARA needs a good atom)

SCN_CNT_CODE = 0x00000020
SCN_MEM_EXECUTE = 0x20000000
GRP_JUMP, GRP_RET, GRP_INT, GRP_BRANCH_RELATIVE = 1, 3, 4, 7


class Section(NamedTuple):
    name: str
    va: int
    data: bytes


class PEInfo(NamedTuple):
    bits: int
    image_base: int
    size_of_image: int
    entry_point: int
    code: List[Section]


# ---------------------------------------------------------------------- PE
def parse_pe(data: bytes) -> Optional[PEInfo]:
    """Minimal PE parser: architecture and executable sections. None if not a PE."""
    try:
        if data[:2] != b"MZ":
            return None
        pe = struct.unpack_from("<I", data, 0x3C)[0]
        if data[pe:pe + 4] != b"PE\0\0":
            return None
        n_sections, = struct.unpack_from("<H", data, pe + 6)
        opt_size, = struct.unpack_from("<H", data, pe + 20)
        opt = pe + 24
        magic, = struct.unpack_from("<H", data, opt)
        if magic == 0x10B:
            bits, image_base = 32, struct.unpack_from("<I", data, opt + 28)[0]
        elif magic == 0x20B:
            bits, image_base = 64, struct.unpack_from("<Q", data, opt + 24)[0]
        else:
            return None
        entry_point, = struct.unpack_from("<I", data, opt + 16)
        size_of_image, = struct.unpack_from("<I", data, opt + 56)
        sections = []
        table = opt + opt_size
        for i in range(min(n_sections, 96)):
            off = table + 40 * i
            if off + 40 > len(data):
                break
            name = data[off:off + 8].rstrip(b"\0").decode("latin-1")
            vsize, va, raw_size, raw_ptr = struct.unpack_from("<IIII", data, off + 8)
            chars, = struct.unpack_from("<I", data, off + 36)
            sections.append((name, vsize, va, raw_size, raw_ptr, chars))
    except struct.error:
        return None

    def body(s):
        name, vsize, va, raw_size, raw_ptr, _ = s
        size = min(raw_size, vsize) if vsize else raw_size
        return Section(name, va, data[raw_ptr:raw_ptr + size])

    code = [body(s) for s in sections if s[5] & (SCN_MEM_EXECUTE | SCN_CNT_CODE)]
    if not code:  # no flags: fall back to the section holding the entry point
        code = [body(s) for s in sections if s[2] <= entry_point < s[2] + max(s[1], s[3])]
    return PEInfo(bits, image_base, size_of_image, entry_point, [s for s in code if s.data])


# ------------------------------------------------------------- disassembly
_DISASM = {}


def _disassembler(bits):
    md = _DISASM.get(bits)
    if md is None:
        md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_32 if bits == 32 else capstone.CS_MODE_64)
        md.detail = True
        md.skipdata = False
        _DISASM[bits] = md
    return md


def _masked(insn, lo, hi):
    """Instruction bytes as YARA hex tokens, build-dependent bytes as '??'."""
    tokens = ["%02X" % b for b in insn.bytes]
    groups = insn.groups
    if insn.imm_size and (GRP_BRANCH_RELATIVE in groups or
                          (insn.imm_size >= 4 and _points_inside(insn, lo, hi))):
        for i in range(insn.imm_offset, insn.imm_offset + insn.imm_size):
            tokens[i] = "??"
    if insn.disp_size >= 4:
        for i in range(insn.disp_offset, insn.disp_offset + insn.disp_size):
            tokens[i] = "??"
    return tokens


def _points_inside(insn, lo, hi):
    raw = bytes(insn.bytes[insn.imm_offset:insn.imm_offset + insn.imm_size])
    value = int.from_bytes(raw, "little")
    return lo <= value < hi


def _is_break(insn):
    """True if a window must not continue past this instruction."""
    groups = insn.groups
    if GRP_RET in groups or GRP_INT in groups:
        return True
    if GRP_JUMP in groups and insn.mnemonic == "jmp":
        return True
    return False


def _code_spans(section, info, data):
    """(start, end) spans of `data` that are not jump tables.

    Compilers put switch tables inside .text: runs of 3+ aligned dwords that are
    addresses (PE32) or RVAs (PE32+) inside this section. Disassembled, they give
    junk instructions made of addresses, so they are cut out."""
    n = len(data) // 4
    if n < 3:
        return [(0, len(data))]
    dw = struct.unpack_from("<%dI" % n, data)
    start = info.image_base + section.va if info.bits == 32 else section.va
    end = start + len(data)
    spans, pos, i = [], 0, 0
    while i < n:
        if start <= dw[i] < end:
            j = i
            while j < n and start <= dw[j] < end:
                j += 1
            if j - i >= 3:
                if 4 * i > pos:
                    spans.append((pos, 4 * i))
                pos = 4 * j
            i = j
        else:
            i += 1
    if pos < len(data):
        spans.append((pos, len(data)))
    return spans


def _runs(section, info, max_code):
    """Yield lists of masked instructions with no break inside."""
    data = section.data[:max_code]
    for lo_off, hi_off in _code_spans(section, info, data):
        yield from _span_runs(section, info, data, lo_off, hi_off)


def _span_runs(section, info, data, pos, limit):
    md = _disassembler(info.bits)
    lo, hi = info.image_base, info.image_base + info.size_of_image
    base = info.image_base + section.va
    data = data[:limit]
    chunk = 1 << 16
    run = []
    while pos < len(data):
        stop = min(pos + chunk, len(data))
        end = pos
        for insn in md.disasm(data[pos:stop], base + pos):
            end = insn.address - base + insn.size
            if insn.bytes[0] == 0xCC or bytes(insn.bytes[:2]) == b"\0\0":  # padding / zeros
                if run:
                    yield run
                run = []
                continue
            run.append(_masked(insn, lo, hi))
            if _is_break(insn):
                yield run
                run = []
        if stop < len(data) and end > stop - 16:
            pos = end  # cut by the chunk boundary: go on from the next instruction
            continue
        # capstone stops at bytes it cannot decode: end the run, skip one byte
        if run:
            yield run
        run = []
        pos = end + 1


# ---------------------------------------------------------------- patterns
def pattern_hash(pattern: str) -> int:
    return int.from_bytes(hashlib.blake2b(pattern.encode("ascii"), digest_size=8).digest(), "little")


def _good_pattern(tokens):
    fixed = sum(1 for t in tokens if t != "??")
    if fixed < MIN_FIXED or fixed * 2 < len(tokens):
        return False
    best = cur = 0
    for t in tokens:
        cur = cur + 1 if t != "??" else 0
        best = max(best, cur)
    return best >= MIN_ATOM


def extract_patterns(data: bytes, window: int = DEFAULT_WINDOW, sample: int = DEFAULT_SAMPLE,
                     max_code: int = DEFAULT_MAX_CODE) -> List[str]:
    """Unique YARA hex patterns (e.g. '8B 45 08 E8 ?? ?? ?? ??') of a PE file, in file order."""
    info = parse_pe(data)
    if info is None:
        return []
    seen, out = set(), []
    budget = max_code
    for section in info.code:
        if budget <= 0:
            break
        for run in _runs(section, info, budget):
            for i in range(len(run) - window + 1):
                tokens = [t for insn in run[i:i + window] for t in insn]
                while tokens and tokens[0] == "??":   # YARA hex strings must not
                    tokens.pop(0)                     # start or end with a wildcard
                while tokens and tokens[-1] == "??":
                    tokens.pop()
                pattern = " ".join(tokens)
                if pattern in seen:
                    continue
                if sample > 1 and pattern_hash(pattern) % sample:
                    continue
                seen.add(pattern)
                if _good_pattern(tokens):
                    out.append(pattern)
        budget -= len(section.data)
    return out


def fixed_bytes(pattern: str) -> int:
    return sum(1 for t in pattern.split() if t != "??")


def file_patterns(task):
    """(path, window, sample, max_code) -> (path, patterns); for process pools."""
    path, window, sample, max_code = task
    try:
        with open(path, "rb") as f:
            data = f.read()
        return path, extract_patterns(data, window, sample, max_code)
    except Exception:
        return path, []


def main(argv=None):
    ap = argparse.ArgumentParser(description="Print the opcode patterns of a PE file")
    ap.add_argument("file")
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    ap.add_argument("--sample", type=int, default=DEFAULT_SAMPLE)
    ap.add_argument("--limit", type=int, default=20, help="patterns to print")
    args = ap.parse_args(argv)
    with open(args.file, "rb") as f:
        data = f.read()
    info = parse_pe(data)
    if info is None:
        raise SystemExit("[E] not a PE32/PE32+ file")
    print("[+] PE%d, image base 0x%X, code sections: %s" % (
        info.bits, info.image_base, ", ".join("%s (%d bytes)" % (s.name, len(s.data)) for s in info.code)))
    patterns = extract_patterns(data, args.window, args.sample)
    print("[+] %d patterns" % len(patterns))
    for p in patterns[:args.limit]:
        print("    { %s }" % p)


if __name__ == "__main__":
    sys.exit(main())
