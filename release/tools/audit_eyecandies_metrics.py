import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scmr_ad.evaluation.cfm99 import calculate_au_pro_pct


LIMITS = (0.30, 0.10, 0.05, 0.01)


def g2sf_compute_pro(predictions, masks, num_thresholds=100):
    """
    G2SF-style sampled PRO:
    100 positions sampled from the pooled normal-pixel scores,
    plus the initial endpoint.
    """
    structure = np.ones((3, 3), dtype=np.uint8)

    components = []
    normal_scores = []

    for pred, gt in zip(predictions, masks):
        labeled, count = label(gt, structure=structure)

        normal_scores.extend(pred[labeled == 0].tolist())

        for k in range(1, count + 1):
            scores = np.sort(pred[labeled == k])
            components.append(scores)

    if not components or not normal_scores:
        raise ValueError("PRO requires anomaly regions and normal pixels.")

    normal_scores = np.sort(np.asarray(normal_scores, dtype=np.float64))

    positions = np.linspace(
        0,
        len(normal_scores) - 1,
        num=num_thresholds,
        dtype=int,
    )

    fprs = [1.0]
    pros = [1.0]

    for pos in positions:
        threshold = normal_scores[pos]
        fpr = 1.0 - (pos + 1) / len(normal_scores)

        overlaps = [
            np.mean(scores > threshold)
            for scores in components
        ]

        fprs.append(float(fpr))
        pros.append(float(np.mean(overlaps)))

    return np.asarray(fprs[::-1]), np.asarray(pros[::-1])


def trapezoid_at_limit(x, y, limit):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    keep = x <= limit
    xx = x[keep]
    yy = y[keep]

    if len(xx) == 0:
        raise ValueError("No PRO points below FPR limit.")

    if xx[-1] < limit:
        right = np.searchsorted(x, limit)

        if right >= len(x):
            raise ValueError("FPR limit exceeds curve.")

        left = right - 1
        if left < 0:
            raise ValueError("Cannot interpolate PRO boundary.")

        if x[right] == x[left]:
            y_limit = y[right]
        else:
            ratio = (limit - x[left]) / (x[right] - x[left])
            y_limit = y[left] + ratio * (y[right] - y[left])

        xx = np.append(xx, limit)
        yy = np.append(yy, y_limit)

    area = np.trapezoid(yy, xx)
    return float(area / limit * 100.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()

    with np.load(input_path, allow_pickle=False) as data:
        predictions = data["prediction_maps"].astype(np.float32)
        masks = data["ground_truth_maps"].astype(np.uint8)

    if predictions.shape != masks.shape:
        raise ValueError("Prediction and GT array shapes differ.")

    if predictions.ndim != 3:
        raise ValueError("Expected N x H x W arrays.")

    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite predictions.")

    if not np.isin(np.unique(masks), [0, 1]).all():
        raise ValueError("GT must be binary.")

    predictions = [x for x in predictions]
    masks = [x for x in masks]

    cfm = calculate_au_pro_pct(
        anomaly_maps=predictions,
        ground_truth_maps=masks,
    )

    fpr, pro = g2sf_compute_pro(
        predictions,
        masks,
        num_thresholds=100,
    )

    rows = []

    key_map = {
        0.30: "AUPRO_30_pct",
        0.10: "AUPRO_10_pct",
        0.05: "AUPRO_05_pct",
        0.01: "AUPRO_01_pct",
    }

    for limit in LIMITS:
        key = key_map[limit]
        g2sf = trapezoid_at_limit(fpr, pro, limit)

        rows.append({
            "fpr_limit": limit,
            "CFM99": float(cfm[key]),
            "G2SF_100": g2sf,
            "absolute_delta": abs(float(cfm[key]) - g2sf),
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "fpr_limit",
                "CFM99",
                "G2SF_100",
                "absolute_delta",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("INPUT:", input_path)
    print("OUTPUT:", output_path)

    for row in rows:
        print(row)

    print("PASS_G2SF_CFM99_COMPARISON")


if __name__ == "__main__":
    main()
