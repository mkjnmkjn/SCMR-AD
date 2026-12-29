"""Explicit support/query mask rotation policy used by the capture pipeline."""
from __future__ import annotations
import numpy as np


def nearest_mask(mask, shape):
    m = np.asarray(mask, bool)
    h, w = map(int, shape)
    yi = np.minimum((np.arange(h) * m.shape[0] // h), m.shape[0] - 1)
    xi = np.minimum((np.arange(w) * m.shape[1] // w), m.shape[1] - 1)
    return m[yi[:, None], xi[None, :]].copy()


def expected_mask(original, angle, grid_size, policy):
    m = np.asarray(original, bool)
    if policy == "single_rotation":
        return np.rot90(nearest_mask(m, (grid_size, grid_size)), angle // 90).copy()
    if policy == "legacy_double_rotation":
        if angle == 0:
            return nearest_mask(m, (grid_size, grid_size))
        m = np.rot90(nearest_mask(m, (32, 32)), angle // 90)
        return np.rot90(nearest_mask(m, (grid_size, grid_size)), angle // 90).copy()
    raise ValueError(policy)


def input_for_provider(original, angle, policy):
    out = dict(original)
    if policy == "legacy_double_rotation" and angle:
        out["global_mask"] = np.rot90(
            nearest_mask(original["global_mask"], (32, 32)), angle // 90
        ).copy()
    elif policy not in ("single_rotation", "legacy_double_rotation"):
        raise ValueError(policy)
    return out
