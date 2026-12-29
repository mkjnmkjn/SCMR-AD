"""Independent normalized image-plane feature alignment and G521 bundle writer.

Numerical interpolation and bundle schema are copied byte-for-byte from the
locked bundle_v21 implementation; no legacy builder import is used.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _load_shard(path: Path, *, stored_half=False):
    with np.load(path, allow_pickle=False) as z:
        raw = z["features"]
        if stored_half and raw.dtype != np.float16:
            raise ValueError("Expected binary16 geometry feature shard: " + str(path))
        feat = raw if stored_half else np.asarray(raw, dtype=np.float32)
        mask = np.asarray(z["mask"], dtype=bool)
        meta = json.loads(str(z["metadata_json"].item()))
    if feat.ndim != 3 or mask.shape != feat.shape[:2] or not np.isfinite(feat).all():
        raise ValueError("invalid feature shard: " + str(path))
    return feat, mask, meta


def resize_masked_features(src_feat: np.ndarray, src_mask: np.ndarray,
                           out_hw=(32, 32), threshold=0.5):
    """Map 40x40 geometry patch centers to the 32x32 RGB normalized image grid.

    This is normalized image-plane center interpolation, not an XYZ-to-camera
    reprojection. RGB and organized XYZ are already paired in the source dataset;
    the 448/560 inputs cover the same square image plane. Invalid geometry cells
    are excluded from interpolation with normalized masked bilinear weights.
    """
    feat = np.asarray(src_feat, dtype=np.float32)
    mask = np.asarray(src_mask, dtype=bool)
    oh, ow = map(int, out_hw)
    ih, iw, dim = feat.shape
    if mask.shape != (ih, iw):
        raise ValueError("source mask shape mismatch")
    ys = (np.arange(oh, dtype=np.float64) + 0.5) * ih / oh - 0.5
    xs = (np.arange(ow, dtype=np.float64) + 0.5) * iw / ow - 0.5
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    wy = ys - y0
    wx = xs - x0
    y1 = y0 + 1
    x1 = x0 + 1
    y0 = np.clip(y0, 0, ih - 1)
    y1 = np.clip(y1, 0, ih - 1)
    x0 = np.clip(x0, 0, iw - 1)
    x1 = np.clip(x1, 0, iw - 1)
    out_num = np.zeros((oh, ow, dim), dtype=np.float32)
    out_den = np.zeros((oh, ow), dtype=np.float32)
    for yy, wyv in ((y0, 1.0 - wy), (y1, wy)):
        for xx, wxv in ((x0, 1.0 - wx), (x1, wx)):
            w = wyv[:, None] * wxv[None, :]
            m = mask[yy[:, None], xx[None, :]].astype(np.float32)
            ww = w * m
            sampled = feat[yy[:, None], xx[None, :], :]
            out_num += sampled * ww[..., None]
            out_den += ww
    valid = out_den >= float(threshold)
    out = out_num / np.maximum(out_den[..., None], 1e-6)
    out[~valid] = 0.0
    return out.astype(np.float32), valid


def _write_npz_atomic(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def build_bundle_v21(capture_root: str | Path, output_path: str | Path, *,
                     category: str, seed: int, support_files: list[str],
                     min_mask_iou_warning: float = 0.80, device: str = "cpu"):
    resize_features = resize_masked_features
    use_cuda_alignment = str(device).startswith("cuda")
    if use_cuda_alignment:
        from .accelerated import stored_grid_resizer
        resize_features = stored_grid_resizer(device)
    root = Path(capture_root)
    out = Path(output_path)
    manifest_path = root / "capture_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("category") != category:
        raise ValueError("capture category mismatch")

    def index_records(records, branch):
        result = {}
        for row in records:
            if row["branch"] != branch:
                continue
            key = (row["source_id"], int(row["angle"])) if row["split"] == "train" else row["image_id"]
            if key in result:
                raise ValueError("duplicate capture identity: " + str(key))
            result[key] = Path(row["path"])
        return result

    support_records = manifest["support_records"]
    query_records = manifest["query_records"]
    s_rgb = index_records(support_records, "rgb")
    s_geo = index_records(support_records, "geometry")
    q_rgb = index_records(query_records, "rgb")
    q_geo = index_records(query_records, "geometry")
    if set(s_rgb) != set(s_geo):
        raise ValueError("support RGB/Geometry source-angle sets differ")
    if set(q_rgb) != set(q_geo):
        raise ValueError("query RGB/Geometry image identity sets differ")

    expected_support_ids = {f"{category}/train/good/{name}" for name in support_files}
    captured_support_ids = {sid for sid, _ in s_rgb}
    if captured_support_ids != expected_support_ids:
        raise ValueError("support IDs differ from frozen selected support files")
    for sid in expected_support_ids:
        angles = {a for s, a in s_rgb if s == sid}
        if angles != {0, 90, 180, 270}:
            raise ValueError("incomplete RGB ROT4 views for " + sid)

    sup_rgb, sup_geo, sup_group, sup_view, sup_angle, sup_patch = [], [], [], [], [], []
    support_audits = []
    for sid, angle in sorted(s_rgb, key=lambda x: (x[0], x[1])):
        rf, rm, rmeta = _load_shard(s_rgb[(sid, angle)])
        gf, gm, gmeta = _load_shard(s_geo[(sid, angle)], stored_half=use_cuda_alignment)
        if rf.shape[:2] != (32, 32) or rf.shape[-1] != 768:
            raise ValueError("RGB B4 feature contract mismatch")
        if gf.shape[:2] != (40, 40) or gf.shape[-1] != 1536:
            raise ValueError("Geometry B4 feature contract mismatch")
        if rmeta.get("source_id") != sid or gmeta.get("source_id") != sid:
            raise ValueError("support source identity mismatch")
        if int(rmeta.get("angle")) != angle or int(gmeta.get("angle")) != angle:
            raise ValueError("support ROT4 angle mismatch")
        g32, gm32 = resize_features(gf, gm, (32, 32))
        inter = rm & gm32
        union = rm | gm32
        common_count = int(inter.sum())
        iou = float(common_count / max(1, int(union.sum())))
        rgb_coverage = float(common_count / max(1, int(rm.sum())))
        geometry_precision = float(common_count / max(1, int(gm32.sum())))
        # IoU is retained as a diagnostic warning, not a hard gate: the two
        # masks were independently rasterized from the same ROI at 32x32 and
        # 40x40. Actual paired rows are restricted to the common intersection.
        if common_count == 0:
            raise ValueError("empty common support foreground: %s angle=%d" % (sid, angle))
        ids = np.flatnonzero(inter.reshape(-1)).astype(np.int16)
        if not len(ids):
            raise ValueError("empty common support foreground: " + sid)
        sup_rgb.append(rf.reshape(-1, 768)[ids].astype(np.float16))
        sup_geo.append(g32.reshape(-1, 1536)[ids].astype(np.float16))
        sup_group.append(np.full(len(ids), sid, dtype="U256"))
        sup_view.append(np.full(len(ids), sid + "#r%03d" % angle, dtype="U300"))
        sup_angle.append(np.full(len(ids), angle, dtype=np.uint16))
        sup_patch.append(ids)
        support_audits.append({"source_id": sid, "angle": angle,
                               "rgb_foreground": int(rm.sum()),
                               "geometry_foreground_registered": int(gm32.sum()),
                               "common_foreground": common_count,
                               "mask_iou": iou,
                               "rgb_coverage": rgb_coverage,
                               "geometry_precision": geometry_precision,
                               "below_iou_warning": bool(iou < min_mask_iou_warning)})

    qry_rgb, qry_geo, qry_img, qry_defect, qry_file, qry_label, qry_patch = [], [], [], [], [], [], []
    query_masks, query_manifest = [], []
    query_audits = []
    for image_id in sorted(q_rgb):
        rf, rm, rmeta = _load_shard(q_rgb[image_id])
        gf, gm, gmeta = _load_shard(q_geo[image_id], stored_half=use_cuda_alignment)
        if rf.shape[:2] != (32, 32) or rf.shape[-1] != 768:
            raise ValueError("query RGB B4 feature contract mismatch")
        if gf.shape[:2] != (40, 40) or gf.shape[-1] != 1536:
            raise ValueError("query Geometry B4 feature contract mismatch")
        if rmeta.get("image_id") != image_id or gmeta.get("image_id") != image_id:
            raise ValueError("query image identity mismatch")
        if int(rmeta["label"]) != int(gmeta["label"]):
            raise ValueError("RGB/Geometry query labels differ")
        g32, gm32 = resize_features(gf, gm, (32, 32))
        inter = rm & gm32
        union = rm | gm32
        common_count = int(inter.sum())
        iou = float(common_count / max(1, int(union.sum())))
        rgb_coverage = float(common_count / max(1, int(rm.sum())))
        geometry_precision = float(common_count / max(1, int(gm32.sum())))
        if common_count == 0:
            raise ValueError("empty common query foreground: %s" % image_id)
        ids = np.flatnonzero(inter.reshape(-1)).astype(np.int16)
        if not len(ids):
            raise ValueError("empty common query foreground: " + image_id)
        label = int(rmeta["label"])
        defect = str(rmeta["defect_type"])
        filename = str(rmeta["file_name"])
        qry_rgb.append(rf.reshape(-1, 768)[ids].astype(np.float16))
        qry_geo.append(g32.reshape(-1, 1536)[ids].astype(np.float16))
        qry_img.append(np.full(len(ids), image_id, dtype="U300"))
        qry_defect.append(np.full(len(ids), defect, dtype="U80"))
        qry_file.append(np.full(len(ids), filename, dtype="U160"))
        qry_label.append(np.full(len(ids), label, dtype=np.int8))
        qry_patch.append(ids)
        query_masks.append(inter.astype(np.uint8))
        query_manifest.append({"image_id": image_id, "defect_type": defect,
                               "file_name": filename, "label": label,
                               "n_common_patches": int(len(ids)),
                               "common_foreground_fraction": float(inter.mean()),
                               "rgb_coverage": rgb_coverage,
                               "geometry_precision": geometry_precision,
                               "mask_iou": iou})
        query_audits.append({"image_id": image_id, "rgb_foreground": int(rm.sum()),
                             "geometry_foreground_registered": int(gm32.sum()),
                             "common_foreground": common_count, "mask_iou": iou,
                             "rgb_coverage": rgb_coverage,
                             "geometry_precision": geometry_precision,
                             "below_iou_warning": bool(iou < min_mask_iou_warning)})

    arrays = {
        "support_rgb": np.concatenate(sup_rgb, axis=0),
        "support_geo": np.concatenate(sup_geo, axis=0),
        "support_group_id": np.concatenate(sup_group),
        "support_view_id": np.concatenate(sup_view),
        "support_angle": np.concatenate(sup_angle),
        "support_patch_id": np.concatenate(sup_patch),
        "query_rgb": np.concatenate(qry_rgb, axis=0),
        "query_geo": np.concatenate(qry_geo, axis=0),
        "query_image_id": np.concatenate(qry_img),
        "query_defect_type": np.concatenate(qry_defect),
        "query_file_name": np.concatenate(qry_file),
        "query_label": np.concatenate(qry_label),
        "query_patch_id": np.concatenate(qry_patch),
        "query_masks": np.stack(query_masks, axis=0).astype(np.uint8),
        "query_image_manifest_json": np.asarray(json.dumps(query_manifest, ensure_ascii=False)),
    }
    metadata = {
        "version": "G521_PAIRED_FEATURE_BUNDLE_V2",
        "bundle_build_revision": "G521_PAIRED_FEATURE_BUNDLE_V2_1",
        "alignment_validation_policy": "symmetric mask IoU is diagnostic only; paired rows use RGB foreground intersected with geometry masked-bilinear valid support",
        "alignment_iou_warning_threshold": float(min_mask_iou_warning),
        "category": category,
        "support_seed": int(seed),
        "k_shots": len(expected_support_ids),
        "support_files": list(support_files),
        "backbone": "DINOv2 ViT-B/14",
        "layer_offsets": [4],
        "one_based_block": 9,
        "sam_enabled": False,
        "support_angles": [0, 90, 180, 270],
        "support_memory": "all valid paired foreground patches from five normal groups and ROT4 views",
        "rgb_native_grid": [32, 32],
        "geometry_native_grid": [40, 40],
        "common_grid": [32, 32],
        "alignment": "normalized image-plane patch-center masked bilinear interpolation; common foreground intersection",
        "alignment_note": "This is not a new camera reprojection; organized RGB/XYZ source samples are paired and use the same normalized square image plane.",
        "feature_dims": {"rgb": 768, "geometry": 1536},
        "storage_dtype": "float16; evaluator converts to float32",
        "query_gt_used_for_feature_selection": False,
        "query_count": len(query_manifest),
        "support_pair_count": len(support_audits),
        "pairing_contract": "same support source + same ROT4 angle + same common-grid patch id",
    }
    arrays["metadata_json"] = np.asarray(json.dumps(metadata, ensure_ascii=False, sort_keys=True))
    _write_npz_atomic(out, **arrays)
    audit = {
        "version": "G521_PAIRED_ALIGNMENT_AUDIT_V2_1",
        "category": category,
        "seed": int(seed),
        "support": support_audits,
        "query": query_audits,
        "support_patch_rows": int(len(arrays["support_rgb"])),
        "query_patch_rows": int(len(arrays["query_rgb"])),
        "query_images": len(query_manifest),
        "min_mask_iou": float(min([x["mask_iou"] for x in support_audits + query_audits])),
        "mean_mask_iou": float(np.mean([x["mask_iou"] for x in support_audits + query_audits])),
        "alignment_iou_warning_threshold": float(min_mask_iou_warning),
        "n_pairs_below_iou_warning": int(sum(x["below_iou_warning"] for x in support_audits + query_audits)),
        "min_rgb_coverage": float(min([x["rgb_coverage"] for x in support_audits + query_audits])),
        "mean_rgb_coverage": float(np.mean([x["rgb_coverage"] for x in support_audits + query_audits])),
        "min_geometry_precision": float(min([x["geometry_precision"] for x in support_audits + query_audits])),
        "mean_geometry_precision": float(np.mean([x["geometry_precision"] for x in support_audits + query_audits])),
        "bundle_path": str(out),
        "bundle_sha256": _sha_file(out),
        "bundle_bytes": out.stat().st_size,
    }
    audit_path = out.with_suffix(".alignment_audit.json")
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit
