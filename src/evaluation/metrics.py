"""Evaluation metrics for multi-horizon flow regression and congestion classification."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, WAPE (%), and R²."""
    yt = y_true.astype(np.float64).ravel()
    yp = y_pred.astype(np.float64).ravel()
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    wape = float(100.0 * np.sum(np.abs(err)) / max(np.sum(np.abs(yt)), 1e-8))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-8))
    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "wape_pct": round(wape, 2),
        "r2": round(r2, 4),
    }


def classification_metrics(
    y_true: np.ndarray, y_probs: np.ndarray, num_classes: int = 3
) -> Dict:
    """Compute Accuracy, Macro-F1, Macro-Precision, Macro-Recall, and Confusion Matrix."""
    yt = y_true.astype(np.int64).ravel()
    yp = np.argmax(y_probs, axis=-1).astype(np.int64).ravel()
    acc = float(np.mean(yt == yp))

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(yt, yp):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1

    f1s, precs, recs = [], [], []
    for c in range(num_classes):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        p_c = tp / max(tp + fp, 1e-8)
        r_c = tp / max(tp + fn, 1e-8)
        f_c = 2.0 * p_c * r_c / max(p_c + r_c, 1e-8)
        precs.append(p_c)
        recs.append(r_c)
        f1s.append(f_c)

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "macro_precision": round(float(np.mean(precs)), 4),
        "macro_recall": round(float(np.mean(recs)), 4),
        "confusion_matrix": cm.tolist(),
    }


def full_evaluation_report(
    y_flow_true: np.ndarray,
    y_flow_pred: np.ndarray,
    y_cong_true: np.ndarray,
    y_cong_probs: np.ndarray,
    horizons_min: List[int] = (5, 10, 15),
    camera_meta: List[Dict] | None = None,
) -> Dict:
    """Aggregate overall, per-horizon, and optional per-camera metrics."""
    overall_reg = regression_metrics(y_flow_true, y_flow_pred)
    overall_cls = classification_metrics(y_cong_true, y_cong_probs)

    per_horizon = {}
    for hi, hm in enumerate(horizons_min):
        per_horizon[f"{hm}m"] = {
            "regression": regression_metrics(y_flow_true[:, hi], y_flow_pred[:, hi]),
            "classification": classification_metrics(y_cong_true[:, hi], y_cong_probs[:, hi]),
        }

    per_camera = {}
    if camera_meta is not None:
        for ni, cam in enumerate(camera_meta):
            per_camera[cam["id"]] = {
                "name": cam["name"],
                "regression": regression_metrics(y_flow_true[:, :, ni], y_flow_pred[:, :, ni]),
                "classification": classification_metrics(y_cong_true[:, :, ni], y_cong_probs[:, :, ni]),
            }

    return {
        "overall": {"regression": overall_reg, "classification": overall_cls},
        "per_horizon": per_horizon,
        "per_camera": per_camera,
    }
