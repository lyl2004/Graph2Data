"""Machine-learning entry package for Graph2Data."""

from __future__ import annotations

import os

# Windows single-process training helpers.
# The current stack may pull both Intel and LLVM OpenMP runtimes through
# different binary wheels. Keep startup stable for local development first.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
