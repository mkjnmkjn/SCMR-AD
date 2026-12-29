import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scmr_ad.evaluation.eyecandies_metrics import (
    evaluate_category,
    macro_average,
    resize_prediction_maps,
)


def main():
    rng = np.random.default_rng(20261128)

    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    image_scores = np.array([0.1, 0.2, 0.8, 0.9])

    predictions = []
    masks = []

    for i in range(4):
        gt = np.zeros((32, 32), dtype=np.uint8)

        if labels[i] == 1:
            gt[10:18, 10:18] = 1

        pred = rng.random((32, 32)).astype(np.float32)

        if labels[i] == 1:
            pred[gt == 1] += 0.8

        predictions.append(pred)
        masks.append(gt)

    # Exact image AUROC.
    expected = roc_auc_score(labels, image_scores) * 100
    assert abs(expected - 100.0) < 1e-10
    print("PASS_EXACT_IMAGE_AUROC")

    # Ties receive half credit.
    tie_auc = roc_auc_score(
        np.array([0, 1]),
        np.array([0.5, 0.5]),
    ) * 100

    assert abs(tie_auc - 50.0) < 1e-10
    print("PASS_AUROC_TIE_HALF_CREDIT")

    # Prediction resizing.
    resized = resize_prediction_maps(
        predictions,
        target_shape=(64, 64),
    )

    assert all(x.shape == (64, 64) for x in resized)
    print("PASS_PREDICTION_RESIZE")

    # Full metric calculation.
    result = evaluate_category(
        labels,
        image_scores,
        predictions,
        masks,
    )

    assert abs(result["I_AUROC_pct"] - 100.0) < 1e-10

    for key, value in result.items():
        assert np.isfinite(value), (key, value)
        assert 0 <= value <= 100, (key, value)
        print(f"{key}: {value:.8f}")

    print("PASS_EYECANDIES_METRIC_CALCULATION")

    # Macro average.
    second = {
        key: value - 10.0
        for key, value in result.items()
    }

    macro = macro_average([result, second])

    for key in result:
        expected = (result[key] + second[key]) / 2
        assert abs(macro[key] - expected) < 1e-10

    print("PASS_CATEGORY_MACRO_AVERAGE")
    print("PASS_EYECANDIES_METRIC_UNIT_TEST")


if __name__ == "__main__":
    main()
