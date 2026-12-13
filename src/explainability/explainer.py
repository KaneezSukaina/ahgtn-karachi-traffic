"""Explainable AI module for AHGTN.

Provides:
  1. Permutation / occlusion feature attribution (model-agnostic SHAP-aligned)
  2. Node-level spatial influence scores (physical + adaptive neighbor attribution)
  3. Faithfulness perturbation curve (sanity check verifying top features drive error)
  4. Concise rule-based human-readable explanation summaries
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from src.data.corridor_simulator import FEATURE_NAMES
from src.models.ahgtn_numpy import AHGTNNumPy


FEATURE_LABELS = {
    "motorcycle_count": "Motorcycle Count",
    "car_count": "Car Count",
    "bus_minibus_count": "Bus / Minibus Count",
    "truck_count": "Truck Count",
    "rickshaw_count": "Rickshaw Count",
    "total_flow": "Total Vehicle Flow",
    "pcu_flow": "PCU-Weighted Flow",
    "occupancy": "Road Occupancy",
    "queue_proxy": "Queue-Length Proxy",
    "sin_tod": "Time-of-Day (sin)",
    "cos_tod": "Time-of-Day (cos)",
    "is_weekend": "Weekend Indicator",
    "rain_intensity": "Rainfall Intensity",
    "incident_flag": "Documented Incident",
}

CONGESTION_LABELS = ["Free Flow", "Moderate", "Severe"]


def compute_global_feature_importance(
    model: AHGTNNumPy,
    x_eval: np.ndarray,
    y_flow_norm: np.ndarray,
    physical_adj: np.ndarray,
    n_samples: int = 160,
    seed: int = 42,
) -> Dict:
    """Compute permutation-based global importance across all 14 traffic features."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(x_eval.shape[0], size=min(n_samples, x_eval.shape[0]), replace=False)
    xs = x_eval[idx]
    ys = y_flow_norm[idx]

    base_f, _ = model.predict(xs, physical_adj)
    base_mae = float(np.mean(np.abs(base_f - ys)))
    base_by_h = np.mean(np.abs(base_f - ys), axis=(0, 2))

    deltas_all = []
    deltas_h = []
    for fi, fname in enumerate(FEATURE_NAMES):
        xp = xs.copy()
        perm = rng.permutation(xp.shape[0])
        xp[:, :, :, fi] = xp[perm, :, :, fi]
        pf, _ = model.predict(xp, physical_adj)
        p_mae = float(np.mean(np.abs(pf - ys)))
        p_by_h = np.mean(np.abs(pf - ys), axis=(0, 2))
        deltas_all.append(max(0.0, p_mae - base_mae))
        deltas_h.append([max(0.0, float(v)) for v in (p_by_h - base_by_h)])

    total = max(sum(deltas_all), 1e-8)
    ranked = sorted(
        [
            {
                "feature": fname,
                "label": FEATURE_LABELS[fname],
                "importance": round(deltas_all[i], 5),
                "share_pct": round(100.0 * deltas_all[i] / total, 2),
                "by_horizon": [round(v, 5) for v in deltas_h[i]],
            }
            for i, fname in enumerate(FEATURE_NAMES)
        ],
        key=lambda r: r["importance"],
        reverse=True,
    )
    return {"base_mae_norm": round(base_mae, 5), "ranked_features": ranked}


def compute_faithfulness_curve(
    model: AHGTNNumPy,
    x_eval: np.ndarray,
    y_flow_norm: np.ndarray,
    physical_adj: np.ndarray,
    ranked_features: List[Dict],
    n_samples: int = 160,
    seed: int = 7,
) -> Dict:
    """Mask top-k ranked features vs. random-k features to validate explanation faithfulness."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(x_eval.shape[0], size=min(n_samples, x_eval.shape[0]), replace=False)
    xs = x_eval[idx]
    ys = y_flow_norm[idx]

    base_f, _ = model.predict(xs, physical_adj)
    base_mae = float(np.mean(np.abs(base_f - ys)))
    order = [FEATURE_NAMES.index(r["feature"]) for r in ranked_features]
    rand_order = rng.permutation(len(FEATURE_NAMES)).tolist()

    ks = [0, 1, 2, 4, 6, 8, 10]
    top_maes = []
    rand_maes = []
    for k in ks:
        if k == 0:
            top_maes.append(round(base_mae, 5))
            rand_maes.append(round(base_mae, 5))
            continue
        xt = xs.copy()
        xr = xs.copy()
        for fi in order[:k]:
            xt[:, :, :, fi] = 0.0
        for fi in rand_order[:k]:
            xr[:, :, :, fi] = 0.0
        ft, _ = model.predict(xt, physical_adj)
        fr, _ = model.predict(xr, physical_adj)
        top_maes.append(round(float(np.mean(np.abs(ft - ys))), 5))
        rand_maes.append(round(float(np.mean(np.abs(fr - ys))), 5))

    return {"k_removed": ks, "top_k_mae_norm": top_maes, "random_k_mae_norm": rand_maes}


def explain_single_prediction(
    model: AHGTNNumPy,
    x_norm: np.ndarray,
    physical_adj: np.ndarray,
    node_idx: int,
    horizon_idx: int,
    camera_meta: List[Dict],
    flow_mean: float,
    flow_std: float,
) -> Dict:
    """Explain one forecast (node, horizon) via baseline-occlusion SHAP approximation."""
    # x_norm shape: (1, T, N, F)
    base_f, base_p = model.predict(x_norm, physical_adj)
    pred_flow = float(base_f[0, horizon_idx, node_idx] * flow_std + flow_mean)
    pred_probs = base_p[0, horizon_idx, node_idx]
    pred_cls = int(np.argmax(pred_probs))

    # Occlude each feature (set to train mean = 0 in z-score space) and measure signed delta
    attributions = []
    for fi, fname in enumerate(FEATURE_NAMES):
        xm = x_norm.copy()
        xm[0, :, :, fi] = 0.0
        mf, _ = model.predict(xm, physical_adj)
        masked_flow = float(mf[0, horizon_idx, node_idx] * flow_std + flow_mean)
        contrib = pred_flow - masked_flow
        attributions.append(
            {
                "feature": fname,
                "label": FEATURE_LABELS[fname],
                "contribution_vpm5": round(contrib, 2),
                "abs_contribution": round(abs(contrib), 2),
            }
        )
    attributions.sort(key=lambda r: r["abs_contribution"], reverse=True)

    # Spatial neighbor influence (blended physical + learned adaptive graph weights)
    a_adp = model.adaptive_adjacency()
    spatial_scores = []
    for j, cam in enumerate(camera_meta):
        if j == node_idx:
            continue
        p_w = float(physical_adj[node_idx, j])
        a_w = float(a_adp[node_idx, j])
        spatial_scores.append(
            {
                "camera_id": cam["id"],
                "name": cam["name"],
                "physical_weight": round(p_w, 3),
                "adaptive_weight": round(a_w, 3),
                "combined": round(0.5 * p_w + 0.5 * a_w, 3),
            }
        )
    spatial_scores.sort(key=lambda r: r["combined"], reverse=True)

    # Concise natural-language summary
    top_pos = [a for a in attributions if a["contribution_vpm5"] > 0][:2]
    top_neg = [a for a in attributions if a["contribution_vpm5"] < 0][:1]
    horizon_min = [5, 10, 15][horizon_idx]
    cam_name = camera_meta[node_idx]["name"]
    cls_name = CONGESTION_LABELS[pred_cls]

    drivers = ", ".join(f"{a['label']} ({a['contribution_vpm5']:+.1f} veh)" for a in top_pos)
    if not drivers:
        drivers = f"{attributions[0]['label']} ({attributions[0]['contribution_vpm5']:+.1f} veh)"
    offset_txt = (
        f"; partially offset by {top_neg[0]['label']} ({top_neg[0]['contribution_vpm5']:+.1f} veh)"
        if top_neg
        else ""
    )
    top_nbr = spatial_scores[0]
    summary = (
        f"Predicted {cls_name} traffic at {cam_name} in +{horizon_min} min "
        f"({pred_flow:.0f} veh/5 min, confidence {pred_probs[pred_cls]*100:.0f}%). "
        f"Primary positive drivers: {drivers}{offset_txt}. "
        f"Strongest spatial influence from {top_nbr['name']} "
        f"(phys={top_nbr['physical_weight']:.2f}, adaptive={top_nbr['adaptive_weight']:.2f})."
    )

    return {
        "camera_id": camera_meta[node_idx]["id"],
        "camera_name": cam_name,
        "horizon_minutes": horizon_min,
        "predicted_flow": round(pred_flow, 1),
        "predicted_class": pred_cls,
        "predicted_label": cls_name,
        "probabilities": [round(float(v), 4) for v in pred_probs],
        "attributions": attributions[:8],
        "spatial_influences": spatial_scores[:4],
        "summary": summary,
    }
