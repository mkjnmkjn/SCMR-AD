"""Direct FP64 normal and half-grid interpolation kernels from A09-5B.

The MVTec native validity rule is unchanged. Eyecandies uses the distinct
M3DM explicit foreground rule (zero transformed Z can be valid). The CUDA
path never changes the mask, precision policy, branch count or KNN scoring.
"""
from __future__ import annotations
import numpy as np
import torch

def resize_bilinear_torch(a, out_hw, torch):
    """Float64, align-corners-false bilinear resize with nearest border clamp.

    This mirrors the frozen scipy.ndimage.map_coordinates(order=1,
    mode='nearest', prefilter=False) coordinate convention. a is HxW or HxWxC.
    """
    src_h, src_w = int(a.shape[0]), int(a.shape[1])
    out_h, out_w = int(out_hw[0]), int(out_hw[1])
    dtype, device = a.dtype, a.device

    ys = torch.arange(out_h, dtype=dtype, device=device)
    xs = torch.arange(out_w, dtype=dtype, device=device)
    ys = torch.clamp((ys + 0.5) * src_h / out_h - 0.5, 0.0, float(src_h - 1))
    xs = torch.clamp((xs + 0.5) * src_w / out_w - 0.5, 0.0, float(src_w - 1))

    y0 = torch.floor(ys).to(torch.long)
    x0 = torch.floor(xs).to(torch.long)
    y1 = torch.clamp(y0 + 1, max=src_h - 1)
    x1 = torch.clamp(x0 + 1, max=src_w - 1)
    wy = (ys - y0.to(dtype))[:, None]
    wx = (xs - x0.to(dtype))[None, :]

    if a.ndim == 2:
        v00 = a[y0[:, None], x0[None, :]]
        v01 = a[y0[:, None], x1[None, :]]
        v10 = a[y1[:, None], x0[None, :]]
        v11 = a[y1[:, None], x1[None, :]]
        top = v00 * (1.0 - wx) + v01 * wx
        bottom = v10 * (1.0 - wx) + v11 * wx
        return top * (1.0 - wy) + bottom * wy

    wy3 = wy[:, :, None]
    wx3 = wx[:, :, None]
    v00 = a[y0[:, None], x0[None, :], :]
    v01 = a[y0[:, None], x1[None, :], :]
    v10 = a[y1[:, None], x0[None, :], :]
    v11 = a[y1[:, None], x1[None, :], :]
    top = v00 * (1.0 - wx3) + v01 * wx3
    bottom = v10 * (1.0 - wx3) + v11 * wx3
    return top * (1.0 - wy3) + bottom * wy3


@torch.no_grad()
def normal_image_fp64(xyz, foreground, radius=2, *, device="cuda", native_foreground=None):
    xyz_np = np.ascontiguousarray(np.asarray(xyz, dtype=np.float32))
    fg_np = np.ascontiguousarray(np.asarray(foreground, dtype=np.bool_))
    if xyz_np.ndim != 3 or xyz_np.shape[-1] != 3 or min(xyz_np.shape[:2]) < 3 or radius < 1:
        raise ValueError("Need organized XYZ and radius >= 1")
    if fg_np.ndim != 2 or not fg_np.size:
        raise ValueError("Need output foreground mask")
    device = torch.device(device)
    dtype = torch.float64
    xyz_t = torch.from_numpy(xyz_np).to(device=device).to(dtype=dtype)
    fg_t = torch.from_numpy(fg_np).to(device=device)
    valid = torch.isfinite(xyz_t).all(dim=-1)
    if native_foreground is None:
        valid = valid & (torch.abs(xyz_t[..., 2]) > 1e-12)
    else:
        native = np.ascontiguousarray(np.asarray(native_foreground, dtype=np.bool_))
        if native.shape != xyz_np.shape[:2]:
            raise ValueError("M3DM native foreground shape mismatch")
        valid = valid & torch.from_numpy(native).to(device=device)
    clean = torch.where(valid[..., None], xyz_t, torch.zeros_like(xyz_t))
    tangents = []
    usable = []
    height, width = int(valid.shape[0]), int(valid.shape[1])

    # Preserve the frozen order: horizontal axis first, then vertical.
    for axis in (1, 0):
        accum = torch.zeros_like(clean)
        count = torch.zeros(valid.shape, dtype=dtype, device=device)

        for offset in range(1, int(radius) + 1):
            if offset >= (width if axis == 1 else height):
                break

            if axis == 1:
                left_valid = valid[:, :-offset]
                right_valid = valid[:, offset:]
                left_clean = clean[:, :-offset, :]
                right_clean = clean[:, offset:, :]
                diff = (right_clean - left_clean) / float(offset)
                weight = (left_valid & right_valid).to(dtype=dtype) / float(offset)
                term = diff * weight[..., None]
                accum[:, :-offset, :] += term
                accum[:, offset:, :] += term
                count[:, :-offset] += weight
                count[:, offset:] += weight
            else:
                left_valid = valid[:-offset, :]
                right_valid = valid[offset:, :]
                left_clean = clean[:-offset, :, :]
                right_clean = clean[offset:, :, :]
                diff = (right_clean - left_clean) / float(offset)
                weight = (left_valid & right_valid).to(dtype=dtype) / float(offset)
                term = diff * weight[..., None]
                accum[:-offset, :, :] += term
                accum[offset:, :, :] += term
                count[:-offset, :] += weight
                count[offset:, :] += weight

        tangent = accum / torch.clamp(count[..., None], min=1e-12)
        tangents.append(tangent)
        usable.append(count > 0)

    cross = torch.cross(tangents[0], tangents[1], dim=-1)
    length = torch.sqrt(torch.sum(cross * cross, dim=-1))
    n0 = torch.sqrt(torch.sum(tangents[0] * tangents[0], dim=-1))
    n1 = torch.sqrt(torch.sum(tangents[1] * tangents[1], dim=-1))
    denom = n0 * n1
    ok = (
        valid & usable[0] & usable[1]
        & (length > 1e-8 * torch.clamp(denom, min=1e-30))
        & (denom > 1e-30)
    )

    result = torch.zeros_like(clean)
    result[..., 2] = 1.0
    result[ok] = cross[ok] / length[ok].unsqueeze(-1)
    result = torch.where((result[..., 2] < 0)[..., None], -result, result)
    normals32 = result.to(torch.float32)
    weight_input = ok.to(torch.float32)
    weighted_normals32 = normals32 * weight_input[..., None]

    out_hw = tuple(int(v) for v in fg_t.shape)
    weight = resize_bilinear_torch(weight_input.to(torch.float64), out_hw, torch)
    value = resize_bilinear_torch(weighted_normals32.to(torch.float64), out_hw, torch)
    value = value / torch.clamp(weight[..., None], min=1e-8)

    norm = torch.sqrt(torch.sum(value * value, dim=-1))
    good = (weight >= 0.5) & (norm > 1e-8)
    value = value / torch.clamp(norm[..., None], min=1e-8)
    neutral = torch.zeros_like(value)
    neutral[..., 2] = 1.0
    value = torch.where(good[..., None], value, neutral)

    encoded = ((value + 1.0) * 0.5).to(torch.float32)
    encoded = torch.where(fg_t[..., None], encoded, torch.zeros_like(encoded))
    final_valid = good & fg_t
    encoded_np = encoded.detach().cpu().numpy()
    final_valid_np = final_valid.detach().cpu().numpy()
    diagnostics = {
        "native_valid_xyz_fraction": float(valid.to(torch.float64).mean().item()),
        "native_valid_normal_fraction": float(ok.to(torch.float64).mean().item()),
        "normal_valid_fraction_in_geometry_fg": float(final_valid_np.sum()) / max(1, int(fg_np.sum())),
        "normal_radius": int(radius), "orientation": "positive_XYZ_Z",
        "missing_foreground_fill": [0.0, 0.0, 1.0],
        "encoding": "float32_(n+1)/2_no_uint8",
    }
    return encoded_np, final_valid_np, diagnostics

def make_plan():
    """Identical fixed 40->32 center coordinates and four-corner order.
    All weights are multiples of 1/64. A finite binary16 value times a
    weight has <=17 significant bits, exactly representable in FP32.
    """
    s=(np.arange(32,dtype=np.float64)+.5)*40/32-.5
    lo=np.floor(s).astype(np.int64); w=s-lo
    plan=[]
    for y,wy in ((lo,1.-w),(lo+1,w)):
        for x,wx in ((lo,1.-w),(lo+1,w)):
            ids=np.clip(y,0,39)[:,None]*40+np.clip(x,0,39)[None,:]
            weight=wy[:,None]*wx[None,:]
            assert np.array_equal(weight*64,np.rint(weight*64)), "Non-dyadic interpolation weight"
            plan.append((ids.reshape(-1).copy(),weight.reshape(-1).astype(np.float32)))
    return plan


PLAN=make_plan()


class TorchResizer:
    def __init__(self, torch, device):
        self.torch=torch; self.device=torch.device(device)
        self.plan=[(torch.from_numpy(i).to(self.device),torch.from_numpy(w).to(self.device)) for i,w in PLAN]

    def resize(self, feat, mask):
        t=self.torch
        if tuple(feat.shape[:2])!=(40,40) or tuple(mask.shape)!=(40,40):
            raise ValueError("Unsupported torch alignment shape")
        f=feat.reshape(1600,-1); m=mask.reshape(-1)
        out=t.zeros((1024,f.shape[1]),device=self.device,dtype=t.float32)
        den=t.zeros(1024,device=self.device,dtype=t.float32)
        # Explicit separate multiplication and addition, no fused compiler or FMA.
        # Dyadic weights * stored half features are exactly representable in FP32.
        for idx,w in self.plan:
            ww=w*m.index_select(0,idx).to(t.float32)
            sampled=f.index_select(0,idx)
            sampled.mul_(ww[:,None]); out.add_(sampled); den.add_(ww)
        valid=den>=.5
        # Double division then round once avoids approximate FP32 reciprocal paths.
        # The denominator is an exact FP32 dyadic sum (for valid cells >= 0.5).
        out=(out.to(t.float64)/den.clamp_min(1e-6)[:,None].to(t.float64)).to(t.float32)
        out=t.where(valid[:,None],out,t.zeros((),dtype=t.float32,device=self.device))
        return out.reshape(32,32,-1),valid.reshape(32,32)


def stored_grid_resizer(device):
    """Return the frozen 40->32 interpolation for float16-origin feature shards."""
    resizer = TorchResizer(torch, device)
    @torch.no_grad()
    def resize(feat, mask, out_hw=(32, 32), threshold=0.5):
        if tuple(out_hw) != (32,32) or threshold != 0.5:
            raise ValueError("Only the frozen grid/threshold are supported")
        feat = np.ascontiguousarray(feat)
        mask = np.ascontiguousarray(mask, dtype=bool)
        # Actual capture shards are validated as float16 at load; avoid a CPU round trip.
        # Explicit FP32 inputs are supported only when they exactly match stored half values.
        if feat.dtype == np.float32:
            if not np.array_equal(feat, feat.astype(np.float16).astype(np.float32)):
                raise ValueError("CUDA alignment requires binary16-origin features")
        elif feat.dtype != np.float16:
            raise ValueError("CUDA alignment expects float16 or exact float32 round trip")
        if not np.isfinite(feat).all():
            raise ValueError("Nonfinite alignment features")
        f = torch.from_numpy(feat).to(device=resizer.device, dtype=torch.float32)
        m = torch.from_numpy(mask).to(resizer.device)
        out, valid = resizer.resize(f, m)
        return out.cpu().numpy(), valid.cpu().numpy()
    return resize


def block9_patch_tokens(backbone, x):
    """Exact A09-5B early exit; no changed batch size, final norm or token order."""
    if len(backbone.blocks) != 12 or bool(getattr(backbone, "chunked_blocks", False)) or bool(getattr(backbone, "bag_of_channels", False)):
        raise RuntimeError("Unsupported DINO block layout for Block-9 early exit")
    tokens = backbone.prepare_tokens_with_masks(x)
    for block in backbone.blocks[:9]:
        tokens = block(tokens)
    tokens = backbone.norm(tokens)
    patch_tokens = tokens[:, 1 + int(getattr(backbone, "num_register_tokens", 0)):, :]
    if patch_tokens.ndim != 3 or patch_tokens.shape[-1] != 768:
        raise RuntimeError("Unexpected Block-9 feature shape")
    return patch_tokens
