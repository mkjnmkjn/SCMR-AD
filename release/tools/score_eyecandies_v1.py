#!/usr/bin/env python3
"""Score a completed Eyecandies capture without rebuilding any features."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scmr_ad.eyecandies_scoring_v1 import main


if __name__ == "__main__":
    raise SystemExit(main())
