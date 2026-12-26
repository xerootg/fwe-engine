#!/usr/bin/env python3
"""Drops the file pages of each FILE with posix_fadvise(POSIX_FADV_DONTNEED): what a run gave back
should not stay in the page cache. Nothing is written. usage: drop_file_pages.py FILE..."""

import os
import sys

for path in sys.argv[1:]:
    with open(path, "rb") as f:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
print(f"file pages dropped on {len(sys.argv) - 1} files")
