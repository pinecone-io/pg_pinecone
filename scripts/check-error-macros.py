#!/usr/bin/env python3
"""error!() raises XX000, which is for can't-happen internal errors only.

Every error!() in pg_pinecone/src carries a "// internal" mark (same line, or the line above);
a user-facing error is a backend::SqlError with a real SQLSTATE and a HINT. Also bans the removed
ereport!(ERROR) and error_with_hint() shapes. Run from the repo root.
"""
import pathlib
import re
import sys

ERROR = re.compile(r"(^|[^`\w])error!\(")
BANNED = re.compile(r"(^|[^`\w])(ereport!\(\s*(?:PgLogLevel::)?ERROR|error_with_hint\()")


def main():
    bad = []
    internal = 0
    for path in sorted(pathlib.Path("pg_pinecone/src").rglob("*.rs")):
        lines = path.read_text().split("\n")
        for i, line in enumerate(lines):
            text = line.strip()
            if text.startswith("//"):
                continue
            if BANNED.search(line):
                bad.append(f"{path}:{i + 1}: use backend::SqlError instead of ereport!()/error_with_hint()")
            if not ERROR.search(line):
                continue
            prev = next((l.strip() for l in reversed(lines[:i]) if l.strip()), "")
            if "// internal" in line or prev.startswith("// internal"):
                internal += 1
            else:
                bad.append(
                    f'{path}:{i + 1}: error!() without a "// internal" mark; '
                    "raise backend::SqlError for a user-facing error"
                )
    if bad:
        print("\n".join(bad))
        return 1
    print(f"ok: {internal} internal error!() sites")
    return 0


sys.exit(main())
