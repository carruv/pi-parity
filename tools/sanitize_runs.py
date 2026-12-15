#!/usr/bin/env python3
"""Copy run files (JSON written by the program) without the fields that hold machine-specific data.

    python3 tools/sanitize_runs.py <input.json> <output.json>

Removed fields (top level only):
    "comando"   the command line of the run; it contains absolute paths of the rented machine
                (checkpoint, log and output directories). The parameters of the run are kept in "parametri".

Everything else is left byte for byte as it was: the field is removed as one line of text (the program writes
one key per line), so no number is parsed and printed again. After writing, the script checks that the two
files, parsed as JSON with every number read as text, are identical except for the removed fields; if not,
it deletes the output and exits with status 1.
"""
import json
import re
import sys

REMOVED_FIELDS = ["comando"]


def parse_numbers_as_text(text):
    return json.loads(text, parse_float=str, parse_int=str)


def sanitize(text):
    for field in REMOVED_FIELDS:
        pattern = re.compile(r'^  "' + re.escape(field) + r'": "(?:[^"\\]|\\.)*",\n', re.MULTILINE)
        text, count = pattern.subn("", text)
        if count > 1:
            raise ValueError(f'field "{field}" found {count} times')
    return text


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    with open(src, encoding="utf-8", newline="") as f:
        original = f.read()
    cleaned = sanitize(original)
    before = parse_numbers_as_text(original)
    after = parse_numbers_as_text(cleaned)
    for field in REMOVED_FIELDS:
        before.pop(field, None)
    if before != after or any(field in after for field in REMOVED_FIELDS):
        sys.exit(f"{src}: the sanitized file differs from the original beyond the removed fields")
    with open(dst, "w", encoding="utf-8", newline="") as f:
        f.write(cleaned)


if __name__ == "__main__":
    main()
