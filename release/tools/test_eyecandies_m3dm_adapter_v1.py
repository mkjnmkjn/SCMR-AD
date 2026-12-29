#!/usr/bin/env python3
"""CPU-only synthetic tests for the SCMR Eyecandies M3DM frontend adapter."""
from __future__ import annotations

import numpy as np

from scmr_ad_frontend.eyecandies.m3dm_geometry_v1 import (
    M3DMGeometryAudit,
    make_m3dm_native_geometry_bundle,
    m3dm_depth_to_world_xyz,
    m3dm_normal_image,
    m3dm_remove_point_cloud_background,
)


def run_self_test():
    # Official homogeneous projection: identity pose and constant metric depth.
    depth = np.ones((512, 512), dtype=np.float32)
    world = m3dm_depth_to_world_xyz(depth, np.eye(4, dtype=np.float64))
    assert world.shape == (512, 512, 3)
    assert world.dtype == np.float64
    assert np.isfinite(world).all()
    assert abs(float(world[256, 256, 2]) - 1.0) < 1e-12

    # Construct an organized world scene for which the M3DM conveyor alignment
    # is identity up to a Y/Z sign flip. Only an interior raised object satisfies
    # the official aligned-Y spatial keep condition.
    yy, xx = np.indices((512, 512), dtype=np.float64)
    scene = np.zeros((512, 512, 3), dtype=np.float64)
    scene[..., 0] = (xx - 256.0) * 0.0005
    scene[..., 1] = 0.0
    scene[..., 2] = 0.9 + yy * (0.2 / 511.0)
    scene[170:330, 180:340, 1] = 0.10

    processed, mask, meta = m3dm_remove_point_cloud_background(scene)
    expected = np.zeros((512, 512), dtype=bool)
    expected[170:330, 180:340] = True
    assert np.array_equal(mask, expected), (
        int(mask.sum()), int(expected.sum()), meta
    )
    assert processed.shape == (512, 512, 3)
    assert processed.dtype == np.float64
    assert np.isfinite(processed).all()
    assert meta["background_sentinel_max_spread"] == 0.0
    assert meta["background_sentinel_first_channel_max_abs"] == 0.0

    bundle = make_m3dm_native_geometry_bundle(
        processed.astype(np.float32),
        mask,
        image_size=448,
        grid_hw=(32, 32),
    )
    assert bundle.residual_image.shape == (448, 448)
    assert bundle.foreground_image.shape == (448, 448)
    assert bundle.foreground_native.shape == (512, 512)
    assert bundle.quality["quality_pass"] is True

    normal, normal_meta = m3dm_normal_image(
        processed.astype(np.float32), mask, output_size=448, radius=2
    )
    assert normal.shape == (448, 448, 3)
    assert normal.dtype == np.float32
    assert np.isfinite(normal).all()
    assert normal_meta["background_excluded_by_explicit_m3dm_mask"] is True

    # Strict-K state fitting uses only the supplied normal support bundle.
    audit = M3DMGeometryAudit(["000.png"])
    support = [{
        "file_name": "000.png",
        "defect_type": "good",
        "label": 0,
        "geometry": bundle,
        "rgb_path": "fixture/000.png",
        "xyz_path": "fixture/000.tiff",
    }]
    depth_state = audit.fit_depth(support, seed=42)
    scalar_state = audit.fit_scalar(
        "plane_black", support, depth_state,
        q_low=2.0, q_high=98.0, max_values_per_image=50000, seed=42
    )
    assert scalar_state.variant == "plane_black"
    assert scalar_state.support_only_fit is True
    assert audit.depth_records[0]["input_files"] == ["000.png"]
    assert audit.scalar_records[0]["input_files"] == ["000.png"]

    print("PASS_M3DM_OFFICIAL_WORLD_PROJECTION_SYNTHETIC")
    print("PASS_M3DM_SPATIAL_BACKGROUND_MASK_SYNTHETIC")
    print("PASS_M3DM_CONSTANT_BACKGROUND_SENTINEL_SYNTHETIC")
    print("PASS_M3DM_NATIVE_BUNDLE_CONTRACT_SYNTHETIC")
    print("PASS_M3DM_MASKED_NORMALS_SYNTHETIC")
    print("PASS_M3DM_SUPPORT_ONLY_DEPTH_SCALAR_FIT_SYNTHETIC")
    print("PASS_EYECANDIES_M3DM_ADAPTER_V1_SELF_TEST")


if __name__ == "__main__":
    run_self_test()
