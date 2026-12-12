#!/usr/bin/env python3
"""Compatibility entry point for the shared VideoLedger utility."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from videoledger.viewer import (
    extract_predicted_letter,
    load_transcripts,
    load_checkpoint_index,
    autodetect_checkpoint,
    build_rows,
    compute_stats,
    build_page,
    make_handler,
    main,
    JOIN_FIELDS,
    HTML_PAGE,
)

__all__ = [
    "HTML_PAGE", "JOIN_FIELDS", "autodetect_checkpoint", "build_page", "build_rows",
    "compute_stats", "extract_predicted_letter", "load_checkpoint_index", "load_transcripts",
    "main", "make_handler",
]


if __name__ == "__main__":
    main()
