from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from scmr_ad.evaluation.cfm99 import calculate_au_pro_pct


METRIC_KEYS = (
    "I_AUROC_pct",
    "P_AUROC_pct",
    "AUPRO_30_pct",
    "AUPRO_10_pct",
    "AUPRO_05_pct",
    "AUPRO_01_pct",
)

PRO_KEYS = METRIC_KEYS[2:]


def validate_inputs(
    image_labels,
    image_scores,
    prediction_maps,
    ground_truth_maps,
):
    labels = np.asarray(image_labels, dtype=np.int64).reshape(-1)
    scores = np.asarray(image_scores, dtype=np.float64).reshape(-1)

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Image labels must be binary.")

    if len(np.unique(labels)) != 2:
        raise ValueError("I-AUROC requires normal and anomalous images.")

    if len(labels) != len(scores):
        raise ValueError("Image labels and scores have different lengths.")

    if not np.isfinite(scores).all():
        raise ValueError("Non-finite image anomaly scores.")

    if len(prediction_maps) != len(ground_truth_maps):
        raise ValueError("Prediction/GT image counts differ.")

    if len(labels) != len(prediction_maps):
        raise ValueError("Image-level and pixel-level counts differ.")

    predictions = []
    masks = []

    for index, (pred, gt) in enumerate(
        zip(prediction_maps, ground_truth_maps)
    ):
        pred = np.asarray(pred, dtype=np.float64)
        gt = np.asarray(gt)

        if pred.ndim != 2 or gt.ndim != 2:
            raise ValueError(f"Image {index}: maps must be 2D.")

        if pred.shape != gt.shape:
            raise ValueError(
                f"Image {index}: prediction/GT shape mismatch: "
                f"{pred.shape} vs {gt.shape}"
            )

        if not np.isfinite(pred).all():
            raise ValueError(f"Image {index}: non-finite prediction.")

        if not np.isin(np.unique(gt), [0, 1, False, True]).all():
            raise ValueError(f"Image {index}: GT must be binary.")

        gt = gt.astype(bool)

        if int(gt.any()) != int(labels[index]):
            raise ValueError(
                f"Image {index}: image label disagrees with pixel GT."
            )

        predictions.append(pred.astype(np.float32))
        masks.append(gt.astype(np.uint8))

    if not any(mask.any() for mask in masks):
        raise ValueError("No positive pixel GT.")

    if not any((mask == 0).any() for mask in masks):
        raise ValueError("No negative pixel GT.")

    return labels, scores, predictions, masks


def resize_prediction_maps(
    prediction_maps,
    target_shape=(512, 512),
):
    """Resize predictions only. Never resize GT masks."""
    target_h, target_w = map(int, target_shape)
    output = []

    for index, pred in enumerate(prediction_maps):
        pred = np.asarray(pred, dtype=np.float32)

        if pred.ndim != 2 or not np.isfinite(pred).all():
            raise ValueError(f"Invalid prediction map: {index}")

        if pred.shape == (target_h, target_w):
            output.append(pred)
            continue

        tensor = torch.from_numpy(
            np.ascontiguousarray(pred)
        )[None, None]

        with torch.inference_mode():
            resized = F.interpolate(
                tensor,
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False,
            )

        output.append(resized[0, 0].numpy())

    return output


def evaluate_category(
    image_labels,
    image_scores,
    prediction_maps,
    ground_truth_maps,
):
    """
    Evaluate one category.

    I-AUROC: exact rank-based image AUROC.
    P-AUROC: exact rank-based AUROC over all pixels in this category.
    AUPRO: independent SCMR-AD CFM99 implementation.
    """
    labels, scores, predictions, masks = validate_inputs(
        image_labels,
        image_scores,
        prediction_maps,
        ground_truth_maps,
    )

    image_auc = roc_auc_score(labels, scores) * 100.0

    pixel_gt = np.concatenate([x.reshape(-1) for x in masks])
    pixel_scores = np.concatenate([x.reshape(-1) for x in predictions])

    pixel_auc = roc_auc_score(pixel_gt, pixel_scores) * 100.0

    pro = calculate_au_pro_pct(
        anomaly_maps=predictions,
        ground_truth_maps=masks,
    )

    result = {
        "I_AUROC_pct": float(image_auc),
        "P_AUROC_pct": float(pixel_auc),
    }

    for key in PRO_KEYS:
        if key not in pro:
            raise RuntimeError(f"CFM99 missing output: {key}")
        result[key] = float(pro[key])

    for key in METRIC_KEYS:
        value = result[key]
        if not np.isfinite(value) or not 0.0 <= value <= 100.0:
            raise RuntimeError(f"Invalid metric: {key}={value}")

    return result


def macro_average(category_results):
    """Equal-weight macro average over categories."""
    if not category_results:
        raise ValueError("No category results.")

    output = {}

    for key in METRIC_KEYS:
        values = np.asarray(
            [float(row[key]) for row in category_results],
            dtype=np.float64,
        )

        if not np.isfinite(values).all():
            raise ValueError(f"Invalid category values: {key}")

        output[key] = float(values.mean())

    return output
