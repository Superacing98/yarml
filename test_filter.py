#!/usr/bin/env python3
import sys

def test_new_extraction(file_path, min_length=6):
    """Test la nuova funzione di estrazione con filtri"""

    print(f"[*] Testing extraction with smart filters\n")

    with open(file_path, 'rb') as f:
        content = f.read()

    strings = set()

    # Estrai ASCII
    i = 0
    while i < len(content):
        if 0x20 <= content[i] <= 0x7E:
            start = i
            while i < len(content) and 0x20 <= content[i] <= 0x7E:
                i += 1

            candidate = content[start:i].decode('ascii', errors='ignore')

            if len(candidate) >= min_length:
                has_letter = any(c.isalpha() for c in candidate)
                has_digit = any(c.isdigit() for c in candidate)
                spec_count = sum(1 for c in candidate if not c.isalnum())
                spec_ratio = spec_count / len(candidate)

                has_path = any(c in '\\/' for c in candidate)
                has_colon = ':' in candidate
                has_space = ' ' in candidate
                looks_good = has_path or (has_colon and has_letter) or has_space

                passes = (has_letter and spec_ratio < 0.7) or looks_good

                if passes:
                    strings.add(candidate)
        else:
            i += 1

    print(f"[+] Total strings extracted: {len(strings)}")

    # Mostra i primi 30
    print(f"\n[*] First 30 extracted strings:\n")
    sorted_strings = sorted(strings, key=len, reverse=True)
    for idx, s in enumerate(sorted_strings[:30], 1):
        print(f"{idx:2d}. ({len(s):3d} chars) {repr(s)}")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python3 test_filter.py <binary>")
        sys.exit(1)
    test_new_extraction(sys.argv[1])
