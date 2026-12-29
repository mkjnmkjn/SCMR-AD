"""Historical two-branch image/pixel readout, preserved without algorithm changes."""
from __future__ import annotations

import numpy as np
from .calibration import EvidenceCalibrator, legacy_stats


def sample_values(values, mask, count):
    v = np.asarray(values, np.float64)[np.asarray(mask, bool)]
    if not len(v) or not np.isfinite(v).all():
        raise ValueError("No finite normal calibration patches")
    if len(v) > count:
        v = v[np.linspace(0, len(v) - 1, count).astype(np.int64)]
    return v


def top_mean(values, mask, ratio=.02):
    v = np.asarray(values, np.float64)[np.asarray(mask, bool)]
    if not len(v) or not np.isfinite(v).all():
        raise ValueError("Empty foreground or invalid score")
    k = max(1, int(np.ceil(len(v) * ratio)))
    return float(np.mean(np.partition(v, len(v) - k)[-k:]))


class Readout:
    """Frozen two-branch normal-only robust calibration and equal fusion."""
    names = ("rgb", "geometry")

    def fit(self, loo, pixel_pools):
        if len(loo) < 3:
            raise ValueError("Need >=3 original normal LOO groups")
        self.image, self.pixel = {}, {}
        for name in self.names:
            m, s = legacy_stats([r[name] for r in loo])
            self.image[name] = EvidenceCalibrator(m, s)
            m, s = legacy_stats(np.concatenate(pixel_pools[name]))
            self.pixel[name] = EvidenceCalibrator(m, s)
        return self

    @staticmethod
    def combine(values):
        return .5 * (values["rgb"] + values["geometry"])

    def score(self, raw):
        e = {n: self.image[n].transform(float(raw[n])) for n in self.names}
        return float(self.combine(e)), e

    def map(self, maps, rgb_mask, geometry_mask):
        masks = {"rgb": rgb_mask, "geometry": geometry_mask}
        evidence = {}
        for name in self.names:
            c = self.pixel[name]
            z = np.clip((np.asarray(maps[name], np.float64) - c.median) / c.scale, -12, 12)
            e = np.logaddexp(0., z) - np.log(2.)
            e = np.where(e < 0, .02 * e, e)
            evidence[name] = np.where(masks[name], e, 0.)
        out = self.combine(evidence)
        foreground = np.asarray(rgb_mask, bool) | np.asarray(geometry_mask, bool)
        out[~foreground] = -.02
        return out.astype(np.float32)

    def summary(self):
        return {
            "fusion": "equal_mean_of_robust_normal_only_evidence",
            "image_calibrators": {k: c.summary() for k, c in self.image.items()},
            "pixel_calibrators": {k: c.summary() for k, c in self.pixel.items()},
            "pixel_map_not_equal_to_image_readout": True,
            "coverage_guarantee": False,
        }
