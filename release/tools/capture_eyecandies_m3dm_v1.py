#!/usr/bin/env python3
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scmr_ad_frontend.eyecandies.capture_m3dm_v1 import main

if __name__ == "__main__":
    raise SystemExit(main())
