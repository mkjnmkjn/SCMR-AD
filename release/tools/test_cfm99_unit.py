import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scmr_ad.evaluation.cfm99 import (
    NUM_THRESHOLDS,
    FPR_LIMITS,
    PRO_KEYS,
    compute_pro,
    calculate_au_pro_pct,
    trapezoid,
)


def reference_cfm(anomaly_maps, ground_truth_maps):
    components = []
    normal_scores = []

    structure = np.ones((3, 3), dtype=int)

    for gt, pred in zip(ground_truth_maps, anomaly_maps):
        labeled, n = label(gt, structure)

        normal_scores.extend(pred[labeled == 0].tolist())

        for k in range(n):
            scores = pred[labeled == k + 1]
            components.append(np.sort(scores))

    normal_scores = np.sort(np.asarray(normal_scores))

    positions = np.linspace(
        0, len(normal_scores) - 1,
        num=99, dtype=int
    )

    fprs = [1.0]
    pros = [1.0]
    thresholds = [0.0]

    for pos in positions:
        threshold = normal_scores[pos]

        fprs.append(1.0 - (pos + 1) / len(normal_scores))

        overlaps = []
        for scores in components:
            overlap = np.mean(scores > threshold)
            overlaps.append(overlap)

        pros.append(float(np.mean(overlaps)))
        thresholds.append(threshold)

    return (
        np.asarray(fprs[::-1]),
        np.asarray(pros[::-1]),
        np.asarray(thresholds[::-1]),
    )


def main():
    # Construct deterministic synthetic anomaly maps.
    rng = np.random.default_rng(20261128)

    masks = []
    predictions = []

    for i in range(3):
        gt = np.zeros((32, 32), dtype=np.uint8)

        gt[5:9, 5:9] = 1
        gt[18:23, 18:23] = 1

        # Two components are 8-connected in the GT.
        if i == 1:
            gt[9, 9] = 1

        pred = rng.random((32, 32)).astype(np.float64)

        # Give defect regions systematically higher scores.
        pred[gt == 1] += 0.5

        masks.append(gt)
        predictions.append(pred)

    # 1. Compare with independent literal CFM reference.
    actual = compute_pro(predictions, masks)
    expected = reference_cfm(predictions, masks)

    assert len(actual) == 3
    assert all(len(x) == 100 for x in actual)

    for name, a, b in zip(
        ["FPR", "PRO", "THRESHOLD"],
        actual,
        expected,
    ):
        np.testing.assert_allclose(
            a, b, rtol=0, atol=1e-12,
            err_msg=name
        )

    assert np.all(np.diff(actual[0]) >= -1e-12)
    assert np.all(np.diff(actual[1]) >= -1e-12)

    print("PASS_CFM_REFERENCE_PARITY")

    # 2. Test boundary interpolation.
    x = np.array([0.0, 0.2, 0.4, 1.0])
    y = np.array([0.0, 0.4, 0.6, 1.0])

    area = trapezoid(x, y, x_max=0.3)

    np.testing.assert_allclose(
        area, 0.085, rtol=0, atol=1e-12
    )

    print("PASS_TRAPEZOID_BOUNDARY")

    # 3. Test all four normalized AUPRO outputs.
    result = calculate_au_pro_pct(
        predictions,
        masks,
    )

    assert tuple(result.keys()) == PRO_KEYS

    for key in PRO_KEYS:
        assert np.isfinite(result[key])
        assert 0 <= result[key] <= 100

        print(key, f"{result[key]:.8f}")

    print("PASS_CFM99_METRICS")
    print("THRESHOLDS:", NUM_THRESHOLDS)
    print("FPR_LIMITS:", FPR_LIMITS)
    print("PASS_CFM99_UNIT_TEST")


if __name__ == "__main__":
    main()
