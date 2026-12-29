"""Deterministic XYZ -> normal image. No support fit, labels, or test statistics.

Finite differences are taken in native XYZ, NOT in the quantized depth image.
The stencil uses valid neighbors only. Invalid normals are an explicit neutral
vector inside the frozen geometry foreground; foreground/scoring masks do not
change between E0/E1. A diagnostic validity mask is saved, not used as a label.
"""
import numpy as np
from scipy.ndimage import map_coordinates


def normals_from_xyz(xyz, radius=2):
    xyz = np.asarray(xyz, np.float64)
    if xyz.ndim != 3 or xyz.shape[-1] != 3 or min(xyz.shape[:2]) < 3 or radius < 1:
        raise ValueError("Need HxWx3 organized XYZ and radius>=1")
    valid = np.isfinite(xyz).all(axis=-1) & (np.abs(xyz[..., 2]) > 1e-12)
    clean = np.where(valid[..., None], xyz, 0.)
    tangents, usable = [], []
    for axis in (1, 0):  # image horizontal and vertical directions
        accum = np.zeros_like(clean)
        count = np.zeros(valid.shape, np.float64)
        for offset in range(1, radius + 1):
            if offset >= valid.shape[axis]:
                break
            left = [slice(None), slice(None)]
            right = [slice(None), slice(None)]
            left[axis] = slice(None, -offset)
            right[axis] = slice(offset, None)
            left, right = tuple(left), tuple(right)
            good = valid[left] & valid[right]
            diff = (clean[right] - clean[left]) / float(offset)
            # Weighted local directional derivatives; zero/NaN points never enter.
            weight = good.astype(np.float64) / offset
            accum[left] += diff * weight[..., None]
            accum[right] += diff * weight[..., None]
            count[left] += weight
            count[right] += weight
        tangent = accum / np.maximum(count[..., None], 1e-12)
        tangents.append(tangent)
        usable.append(count > 0)
    cross = np.cross(tangents[0], tangents[1])
    length = np.linalg.norm(cross, axis=-1)
    denom = np.linalg.norm(tangents[0], axis=-1) * np.linalg.norm(tangents[1], axis=-1)
    ok = valid & usable[0] & usable[1] & (length > 1e-8 * np.maximum(denom, 1e-30)) & (denom > 1e-30)
    result = np.zeros_like(clean)
    result[..., 2] = 1.
    result[ok] = cross[ok] / length[ok, None]
    # Fixed convention: normal lies in the non-negative XYZ-Z hemisphere.
    result[result[..., 2] < 0] *= -1.
    return result.astype(np.float32), ok


def resize_bilinear(array, size):
    a = np.asarray(array)
    h, w = (size, size) if isinstance(size, int) else size
    ys = np.clip((np.arange(h) + .5) * a.shape[0] / h - .5, 0, a.shape[0] - 1)
    xs = np.clip((np.arange(w) + .5) * a.shape[1] / w - .5, 0, a.shape[1] - 1)
    grid = np.meshgrid(ys, xs, indexing="ij")
    if a.ndim == 2:
        return map_coordinates(a.astype(np.float64), grid, order=1, mode="nearest", prefilter=False)
    return np.stack([resize_bilinear(a[..., c], (h, w)) for c in range(a.shape[-1])], axis=-1)


def normal_image(xyz, foreground, radius=2):
    foreground = np.asarray(foreground, bool)
    normals, valid = normals_from_xyz(xyz, radius)
    # Mask-aware resize avoids interpolating missing XYZ as a geometric surface.
    weight = resize_bilinear(valid.astype(np.float32), foreground.shape)
    value = resize_bilinear(normals * valid[..., None], foreground.shape)
    value /= np.maximum(weight[..., None], 1e-8)
    norm = np.linalg.norm(value, axis=-1)
    good = (weight >= .5) & (norm > 1e-8)
    value /= np.maximum(norm[..., None], 1e-8)
    value[~good] = (0., 0., 1.)
    encoded = ((value + 1.) * .5).astype(np.float32)
    encoded[~foreground] = 0.
    return encoded, good & foreground, {
        "native_valid_xyz_fraction": float((np.isfinite(xyz).all(-1) & (np.abs(xyz[..., 2]) > 1e-12)).mean()),
        "native_valid_normal_fraction": float(valid.mean()),
        "normal_valid_fraction_in_geometry_fg": float((good & foreground).sum() / max(1, foreground.sum())),
        "normal_radius": int(radius), "orientation": "positive_XYZ_Z",
        "missing_foreground_fill": [0., 0., 1.], "encoding": "float32_(n+1)/2_no_uint8",
    }


def rotate_normal_image(encoded, foreground, angle, policy="image_xy"):
    if angle not in (0, 90, 180, 270) or policy not in ("image_xy", "fixed_xyz"):
        raise ValueError("Invalid rotation")
    a = np.asarray(encoded, np.float32)
    if a.ndim != 3 or a.shape[-1] != 3 or a.shape[0] != a.shape[1]:
        raise ValueError("Need square HxWx3 normal image")
    out = np.rot90(a, angle // 90).copy()
    mask = np.rot90(np.asarray(foreground, bool), angle // 90)
    if policy == "image_xy":
        # x-right, y-down normal encoding: CCW image turn maps (nx,ny)->(ny,-nx).
        # This is a declared representation augmentation, NOT an exact 3D render.
        vec = out * 2. - 1.
        for _ in range(angle // 90):
            x = vec[..., 0].copy()
            vec[..., 0] = vec[..., 1]
            vec[..., 1] = -x
        out = (vec + 1.) * .5
    out[~mask] = 0.
    return np.ascontiguousarray(out, dtype=np.float32)
