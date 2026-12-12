#!/usr/bin/env python3
"""Compatibility entry point for the shared VideoLedger utility."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from videoledger.submission import (
    extract_letter,
    get_example_id,
    validate_letter,
    build_submission,
    main,
    LETTERS,
)

__all__ = [
    "LETTERS", "build_submission", "extract_letter", "get_example_id", "main",
    "validate_letter",
]


if __name__ == "__main__":
    main()
