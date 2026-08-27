#!/usr/bin/env python
"""Pre-commit hook: block commits containing org-specific sensitive identifiers.

detect-secrets recognizes the *shape* of credentials (base64/hex entropy,
known token prefixes) but has no concept of what a participant ID looks
like. This hook fills that gap with a small, explicit regex allowlist that
the team edits directly.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

# Participant ID format: a single digit, a hyphen, then 3-5 digits.
# Add other org-specific patterns here as needed. # pragma: allowlist secret
SENSITIVE_PATTERNS: dict[str, re.Pattern[str]] = {
    "participant_id": re.compile(r"\b\d-\d{3,5}\b"),
}

# Paths that are allowed to contain the above patterns because they hold
# de-identified sample/ground-truth data that is intentionally checked in.
EXEMPT_PATHS = (
    "sample_files/",
    "ground_truth_files/",
    "data_dictionary/",
    "nlp_features/sample_text/",
    "nlp_features/datasets/",
)

ALLOWLIST_MARKER = "pragma: allowlist secret"


def is_exempt(path: str) -> bool:
    normalized = path.replace("\\", "/")
    return any(normalized.startswith(prefix) or f"/{prefix}" in normalized for prefix in EXEMPT_PATHS)


def find_matches(path: Path) -> list[tuple[int, str, str]]:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except (OSError, UnicodeDecodeError):
        return []

    findings = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if ALLOWLIST_MARKER in line:
            continue
        for name, pattern in SENSITIVE_PATTERNS.items():
            match = pattern.search(line)
            if match:
                findings.append((line_no, name, match.group(0)))
    return findings


def main(argv: list[str]) -> int:
    exit_code = 0
    for arg in argv:
        path = Path(arg)
        if is_exempt(arg) or not path.is_file():
            continue

        for line_no, pattern_name, snippet in find_matches(path):
            exit_code = 1
            print(
                f"{arg}:{line_no}: possible {pattern_name} found ({snippet!r}). "
                f"Remove it, or if this is a false positive add "
                f"'# {ALLOWLIST_MARKER}' on that line, or adjust "
                f"SENSITIVE_PATTERNS/EXEMPT_PATHS in scripts/check_sensitive_patterns.py.",
                file=sys.stderr,
            )

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
