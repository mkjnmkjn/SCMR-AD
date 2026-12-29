#!/usr/bin/env python3
"""Executable entry for the isolated Eyecandies image_4 / First-K capture."""
from pathlib import Path
import sys

RELEASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE_ROOT / "src"))

from scmr_ad_frontend.eyecandies.capture_v1 import main

if __name__ == "__main__":
    raise SystemExit(main())
