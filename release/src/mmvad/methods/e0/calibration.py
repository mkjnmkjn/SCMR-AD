"""Normal-only robust calibration primitives ported from G521 Few-shot V2."""
from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np

FLOOR = 1e-6


def validate_values(values):
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 1 or len(a) < 3 or not np.isfinite(a).all():
        raise ValueError("Calibration needs >=3 finite original-group normal scores; no silent filtering")
    return a


def legacy_stats(values):
    a = validate_values(values)
    m = float(np.median(a))
    mad = float(np.median(np.abs(a - m)))
    q25, q75 = np.percentile(a, [25., 75.])
    s = max(1.4826 * mad, float((q75-q25)/1.349), .25*float(np.std(a)), FLOOR)
    return m, s


@dataclass
class EvidenceCalibrator:
    """Exact scalar transform used by the historical E0 Readout."""
    median: float
    scale: float
    negative_slope: float = .02

    def transform(self, value):
        if not np.isfinite(value):
            raise ValueError("Non-finite score")
        z = float(np.clip((float(value)-self.median)/self.scale, -12., 12.))
        e = math.log1p(math.exp(z))-math.log(2.)
        return float(e*self.negative_slope if e < 0 else e)

    def summary(self):
        return {
            "median": self.median,
            "scale": self.scale,
            "negative_slope": self.negative_slope,
        }
