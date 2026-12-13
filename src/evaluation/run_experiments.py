"""Reproducible end-to-end training, baseline comparison, ablation, and XAI pipeline.

Usage:
    python -m src.evaluation.run_experiments
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np

from src.data.corridor_simulator import (
    FEATURE_NAMES,
    create_windowed_splits,
    generate_corridor_dataset,
)
from src.evaluation.metrics import full_evaluation_report
from src.explainability.explainer import (
    compute_faithfulness_curve,
    compute_global_feature_importance,
    explain_single_prediction,
)
from src.models.ahgtn_numpy import AHGTNConfig, AHGTNNumPy, train_ahgtn
from src.models.baselines import HistoricalAverageBaseline, RidgeMLBaseline


def _measure_latency_ms(fn, repeats: int = 12) -> float:
    fn()  # warm-up
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    return round(1000.0 * (time.perf_counter() - t0) / repeats, 3)


def run_all() -> Dict:
    root = Path(__file__).resolve().parent.parent.parent
    cfg_path = root / "configs" / "corridor_config.json"
    out_dir = root / "outputs"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Generating University Road (Karachi) synthetic corridor dataset...")
    ds = generate_corridor_dataset(cfg_path, save_npz=True)
    cfg = ds.config
    splits = create_windowed_splits(
        ds,
        window_steps=cfg["window_steps"],
        horizons=cfg["horizons_steps"],
        train_ratio=cfg["splits"]["train_ratio"],
        val_ratio=cfg["splits"]["val_ratio"],
    )
    flow_mean, flow_std = splits["flow_mean"], splits["flow_std"]
    horizons_min = cfg["horizons_minutes"]
    cw = tuple(cfg["training"]["class_weights"])

    y_te_f = splits["test"]["y_flow"]
    y_te_c = splits["test"]["y_cong"]
    x_te = splits["test"]["x"]
    x_te_raw = splits["test"]["x_raw"]

    print(f"  Train={splits['train']['x'].shape[0]}, Val={splits['val']['x'].shape[0]}, "
          f"Test={x_te.shape[0]} windows | Nodes={len(ds.camera_meta)}, Features={len(FEATURE_NAMES)}")
    print(f"  Test congestion distribution [Free, Mod, Sev]: "
          f"{np.bincount(y_te_c.ravel(), minlength=3).tolist()}")

    results: Dict = {
        "meta": {
            "corridor": cfg["corridor"],
            "data_source": "Physics-inspired synthetic University Road benchmark (pending formal CCTV authorization)",
            "num_days": cfg["num_days"],
            "time_bin_minutes": cfg["time_bin_minutes"],
            "window_steps": cfg["window_steps"],
            "horizons_minutes": horizons_min,
            "train_windows": int(splits["train"]["x"].shape[0]),
            "val_windows": int(splits["val"]["x"].shape[0]),
            "test_windows": int(x_te.shape[0]),
            "feature_names": FEATURE_NAMES,
            "cameras": ds.camera_meta,
            "congestion_dist_test": np.bincount(y_te_c.ravel(), minlength=3).tolist(),
        },
        "models": {},
        "ablations": {},
        "camera_held_out": {},
        "graphs": {
            "physical_adj": np.round(ds.physical_adj, 4).tolist(),
        },
    }

    # --- Baseline 1: Historical Average ---
    print("[2/6] Training Baseline 1: Historical Average...")
    ha = HistoricalAverageBaseline(steps_per_day=(24 * 60) // cfg["time_bin_minutes"])
    ha.fit(
        splits["train"]["x_raw"],
        splits["train"]["y_flow"],
        splits["train"]["y_cong"],
        splits["train"]["sample_t"],
    )
    ha_f, ha_p = ha.predict(x_te_raw, splits["test"]["sample_t"])
    ha_lat = _measure_latency_ms(lambda: ha.predict(x_te_raw[:64], splits["test"]["sample_t"][:64]))
    results["models"]["Historical Average"] = full_evaluation_report(
        y_te_f, ha_f, y_te_c, ha_p, horizons_min, ds.camera_meta
    )
    results["models"]["Historical Average"]["latency_ms_64win"] = ha_lat

    # --- Baseline 2: Ridge ML ---
    print("[2/6] Training Baseline 2: Ridge ML (Tabular Lag Features)...")
    rml = RidgeMLBaseline(alpha=10.0)
    rml.fit(splits["train"]["x"], splits["train"]["y_flow_norm"], splits["train"]["y_cong"])
    rml_fn, rml_p = rml.predict(x_te)
    rml_f = rml_fn * flow_std + flow_mean
    rml_lat = _measure_latency_ms(lambda: rml.predict(x_te[:64]))
    results["models"]["Ridge ML"] = full_evaluation_report(
        y_te_f, rml_f, y_te_c, rml_p, horizons_min, ds.camera_meta
    )
    results["models"]["Ridge ML"]["latency_ms_64win"] = rml_lat

    # --- Shared training helper for neural variants ---
    def run_variant(name: str, cfg_overrides: Dict, epochs: int = 24, verbose: bool = False, seed_override: int | None = None):
        mc = AHGTNConfig(
            num_nodes=len(ds.camera_meta),
            num_features=len(FEATURE_NAMES),
            window_steps=cfg["window_steps"],
            num_horizons=len(horizons_min),
            hidden_dim=cfg["training"]["hidden_dim"],
            adaptive_dim=cfg["training"]["adaptive_embed_dim"],
            seed=cfg["seed"] if seed_override is None else seed_override,
            **cfg_overrides,
        )
        m = AHGTNNumPy(mc)
        hist = train_ahgtn(
            m,
            splits,
            ds.physical_adj,
            epochs=epochs,
            batch_size=cfg["training"]["batch_size"],
            lr=cfg["training"]["learning_rate"],
            weight_decay=cfg["training"]["weight_decay"],
            class_weights=cw,
            verbose=verbose,
        )
        pred_fn, pred_p = m.predict(x_te, ds.physical_adj)
        pred_f = pred_fn * flow_std + flow_mean
        lat = _measure_latency_ms(lambda: m.predict(x_te[:64], ds.physical_adj))
        rep = full_evaluation_report(y_te_f, pred_f, y_te_c, pred_p, horizons_min, ds.camera_meta)
        rep["latency_ms_64win"] = lat
        rep["history"] = hist
        rep["param_count"] = int(sum(v.size for v in m.params.values()))
        return m, rep, pred_f, pred_p

    # --- Baseline 3: TCN-GRU (No Graph) ---
    print("[3/6] Training Baseline 3: TCN-GRU (Temporal-Only, No Graph)...", flush=True)
    tg_model, rep_tg, tg_pred_f, tg_pred_p = run_variant(
        "TCN-GRU (No Graph)",
        {"use_physical_graph": False, "use_adaptive_graph": False, "use_gated_fusion": False},
        epochs=14,
    )
    results["models"]["TCN-GRU (No Graph)"] = rep_tg

    # --- Baseline 4: Fixed-Graph ST-GNN ---
    print("[3/6] Training Baseline 4: Fixed-Graph ST-GNN (Physical Graph Only)...", flush=True)
    fg_model, rep_fg, fg_pred_f, fg_pred_p = run_variant(
        "Fixed-Graph ST-GNN",
        {"use_physical_graph": True, "use_adaptive_graph": False},
        epochs=14,
    )
    results["models"]["Fixed-Graph ST-GNN"] = rep_fg

    # --- Proposed Full Model: AHGTN ---
    print("[4/6] Training Proposed Model: AHGTN (Full Adaptive Hybrid)...")
    ahgtn_model, rep_ahgtn, ahgtn_pred_f, ahgtn_pred_p = run_variant(
        "AHGTN (Proposed)", {}, epochs=cfg["training"]["epochs"], verbose=True
    )
    results["models"]["AHGTN (Proposed)"] = rep_ahgtn
    results["graphs"]["adaptive_adj"] = np.round(ahgtn_model.adaptive_adjacency(), 4).tolist()

    # Save trained AHGTN checkpoint for live MVP portal inference
    ahgtn_model.save(
        ckpt_dir / "ahgtn_best.npz",
        extra_meta={
            "feat_mean": splits["feat_mean"].tolist(),
            "feat_std": splits["feat_std"].tolist(),
            "flow_mean": flow_mean,
            "flow_std": flow_std,
            "physical_adj": ds.physical_adj.tolist(),
        },
    )

    # --- Ablation Suite ---
    print("[5/6] Running controlled AHGTN ablation suite...")
    ablation_specs = {
        "w/o Adaptive Graph": {"use_adaptive_graph": False},
        "w/o Physical Graph": {"use_physical_graph": False},
        "w/o TCN": {"use_tcn": False},
        "w/o GRU": {"use_gru": False},
        "w/o Context Features": {"use_context": False},
        "w/o Gated Fusion": {"use_gated_fusion": False},
    }
    for label, ov in ablation_specs.items():
        print(f"  - Ablation: {label}", flush=True)
        _, rep_ab, _, _ = run_variant(label, ov, epochs=12)
        results["ablations"][label] = {
            "overall": rep_ab["overall"],
            "per_horizon": rep_ab["per_horizon"],
            "latency_ms_64win": rep_ab["latency_ms_64win"],
        }

    # --- Camera-Held-Out Spatial Generalization Test ---
    # Zero out held-out camera's direct flow/count observations at test time so
    # AHGTN must infer it purely via spatial graph propagation + context.
    ho_idx = int(cfg["splits"]["held_out_camera_idx"])
    ho_name = ds.camera_meta[ho_idx]["name"]
    print(f"[5/6] Camera-held-out spatial test on {ds.camera_meta[ho_idx]['id']} ({ho_name})...")
    x_ho = x_te.copy()
    x_ho[:, :, ho_idx, 0:9] = 0.0  # remove all observed traffic counts/occ/queue at held-out node
    ho_fn, ho_p = ahgtn_model.predict(x_ho, ds.physical_adj)
    ho_f = ho_fn * flow_std + flow_mean
    # Compare with Historical Average fallback on the same camera
    results["camera_held_out"] = {
        "camera_id": ds.camera_meta[ho_idx]["id"],
        "camera_name": ho_name,
        "ahgtn_normal": full_evaluation_report(
            y_te_f[:, :, ho_idx : ho_idx + 1],
            ahgtn_pred_f[:, :, ho_idx : ho_idx + 1],
            y_te_c[:, :, ho_idx : ho_idx + 1],
            ahgtn_pred_p[:, :, ho_idx : ho_idx + 1],
            horizons_min,
        )["overall"],
        "ahgtn_held_out_masked": full_evaluation_report(
            y_te_f[:, :, ho_idx : ho_idx + 1],
            ho_f[:, :, ho_idx : ho_idx + 1],
            y_te_c[:, :, ho_idx : ho_idx + 1],
            ho_p[:, :, ho_idx : ho_idx + 1],
            horizons_min,
        )["overall"],
        "ha_reference": full_evaluation_report(
            y_te_f[:, :, ho_idx : ho_idx + 1],
            ha_f[:, :, ho_idx : ho_idx + 1],
            y_te_c[:, :, ho_idx : ho_idx + 1],
            ha_p[:, :, ho_idx : ho_idx + 1],
            horizons_min,
        )["overall"],
    }

    # --- Multi-Seed Variance Check (AHGTN: seeds 42, 101, 202) ---
    print("[5/6] Running 3-seed stability check for AHGTN...", flush=True)
    seed_rows = [
        {
            "seed": cfg["seed"],
            "mae": rep_ahgtn["overall"]["regression"]["mae"],
            "rmse": rep_ahgtn["overall"]["regression"]["rmse"],
            "r2": rep_ahgtn["overall"]["regression"]["r2"],
            "macro_f1": rep_ahgtn["overall"]["classification"]["macro_f1"],
            "macro_pr_auc": rep_ahgtn["overall"]["classification"]["macro_pr_auc"],
        }
    ]
    for s_val in (101, 202):
        _, rep_s, _, _ = run_variant(f"AHGTN-seed{s_val}", {}, epochs=14, seed_override=s_val)
        seed_rows.append(
            {
                "seed": s_val,
                "mae": rep_s["overall"]["regression"]["mae"],
                "rmse": rep_s["overall"]["regression"]["rmse"],
                "r2": rep_s["overall"]["regression"]["r2"],
                "macro_f1": rep_s["overall"]["classification"]["macro_f1"],
                "macro_pr_auc": rep_s["overall"]["classification"]["macro_pr_auc"],
            }
        )
    results["multi_seed"] = {
        "seeds": seed_rows,
        "mae_mean": round(float(np.mean([r["mae"] for r in seed_rows])), 3),
        "mae_std": round(float(np.std([r["mae"] for r in seed_rows])), 3),
        "rmse_mean": round(float(np.mean([r["rmse"] for r in seed_rows])), 3),
        "rmse_std": round(float(np.std([r["rmse"] for r in seed_rows])), 3),
        "r2_mean": round(float(np.mean([r["r2"] for r in seed_rows])), 4),
        "r2_std": round(float(np.std([r["r2"] for r in seed_rows])), 4),
        "f1_mean": round(float(np.mean([r["macro_f1"] for r in seed_rows])), 4),
        "f1_std": round(float(np.std([r["macro_f1"] for r in seed_rows])), 4),
        "pr_auc_mean": round(float(np.mean([r["macro_pr_auc"] for r in seed_rows])), 4),
        "pr_auc_std": round(float(np.std([r["macro_pr_auc"] for r in seed_rows])), 4),
    }

    # --- Rare-Case / Disruptive Regime Evaluation (Incidents or Heavy Rain) ---
    # Directly tests extreme-condition reliability (Criteria 2: rare case finding).
    print("[5/6] Evaluating rare-case disruptive regime (incidents / monsoon rain)...", flush=True)
    rain_last = x_te_raw[:, -1, :, 12]  # (B, N)
    inc_last = x_te_raw[:, -1, :, 13]   # (B, N)
    disrupt_mask = (rain_last > 0.20) | (inc_last > 0.20)
    # Expand across horizon dimension
    dm_hz = np.repeat(disrupt_mask[:, None, :], len(horizons_min), axis=1)
    n_disrupt = int(dm_hz.sum())
    rare_cases = {"num_disrupted_points": n_disrupt, "pct_of_test": round(100.0 * n_disrupt / dm_hz.size, 2), "models": {}}
    if n_disrupt > 0:
        for mlabel, pf, pp in [
            ("Historical Average", ha_f, ha_p),
            ("Ridge ML", rml_f, rml_p),
            ("TCN-GRU (No Graph)", tg_pred_f, tg_pred_p),
            ("Fixed-Graph ST-GNN", fg_pred_f, fg_pred_p),
            ("AHGTN (Proposed)", ahgtn_pred_f, ahgtn_pred_p),
        ]:
            from src.evaluation.metrics import regression_metrics, classification_metrics

            rare_cases["models"][mlabel] = {
                "regression": regression_metrics(y_te_f[dm_hz], pf[dm_hz]),
                "classification": classification_metrics(y_te_c[dm_hz], pp[dm_hz]),
            }
    results["rare_case_stress_test"] = rare_cases

    # --- Missing CCTV Frame / Sensor Dropout Robustness ---
    print("[5/6] Running missing-frame dropout robustness test (0%, 10%, 20%, 30%)...", flush=True)
    drop_rates = [0.0, 0.10, 0.20, 0.30]
    rng_d = np.random.default_rng(777)
    dropout_res = {"rates_pct": [int(r * 100) for r in drop_rates], "models": {k: [] for k in ("Ridge ML", "TCN-GRU", "Fixed-Graph GNN", "AHGTN")}}
    for rate in drop_rates:
        if rate == 0.0:
            xd = x_te
        else:
            xd = x_te.copy()
            mask = rng_d.random(size=xd[:, :, :, 0:9].shape) < rate
            xd[:, :, :, 0:9][mask] = 0.0  # simulate dropped/corrupted camera bins
        rf_n, _ = rml.predict(xd)
        tf_n, _ = tg_model.predict(xd, ds.physical_adj)
        ff_n, _ = fg_model.predict(xd, ds.physical_adj)
        af_n, _ = ahgtn_model.predict(xd, ds.physical_adj)
        for key, fn in [("Ridge ML", rf_n), ("TCN-GRU", tf_n), ("Fixed-Graph GNN", ff_n), ("AHGTN", af_n)]:
            pred_v = fn * flow_std + flow_mean
            mae_v = round(float(np.mean(np.abs(pred_v - y_te_f))), 2)
            dropout_res["models"][key].append(mae_v)
    results["dropout_robustness"] = dropout_res

    # --- Explainability & Faithfulness ---
    print("[6/6] Computing permutation feature importance & faithfulness curve...")
    g_imp = compute_global_feature_importance(
        ahgtn_model, x_te, splits["test"]["y_flow_norm"], ds.physical_adj, n_samples=180
    )
    faith = compute_faithfulness_curve(
        ahgtn_model,
        x_te,
        splits["test"]["y_flow_norm"],
        ds.physical_adj,
        g_imp["ranked_features"],
        n_samples=180,
    )
    # Pick a representative high-congestion evening peak window at NIPA Chowrangi
    peak_candidates = np.where((y_te_c[:, 1, ho_idx] == 2))[0]
    ex_idx = int(peak_candidates[len(peak_candidates) // 2]) if len(peak_candidates) else 10
    local_ex = explain_single_prediction(
        ahgtn_model,
        x_te[ex_idx : ex_idx + 1],
        ds.physical_adj,
        ho_idx,
        1,
        ds.camera_meta,
        flow_mean,
        flow_std,
    )
    results["explainability"] = {
        "global": g_imp,
        "faithfulness": faith,
        "sample_local": local_ex,
    }

    # Save a 288-step (24-hour) test timeline for plotting & dashboard replay
    day_len = min(288, x_te.shape[0])
    # Center around the last day with an incident if possible
    t_arr = splits["test"]["sample_t"]
    inc_mask = ds.features[t_arr, ho_idx, 13] > 0.5
    if np.any(inc_mask):
        center = int(np.where(inc_mask)[0][0])
        start_tl = max(0, min(x_te.shape[0] - day_len, center - day_len // 2))
    else:
        start_tl = max(0, x_te.shape[0] - day_len)
    end_tl = start_tl + day_len

    timeline = {
        "node_idx": ho_idx,
        "camera_id": ds.camera_meta[ho_idx]["id"],
        "camera_name": ho_name,
        "timestamps_min": [int(v) for v in ds.timestamps_min[t_arr[start_tl:end_tl]]],
        "true_flow_5m": np.round(y_te_f[start_tl:end_tl, 0, ho_idx], 1).tolist(),
        "pred_flow_5m": np.round(ahgtn_pred_f[start_tl:end_tl, 0, ho_idx], 1).tolist(),
        "true_flow_15m": np.round(y_te_f[start_tl:end_tl, 2, ho_idx], 1).tolist(),
        "pred_flow_15m": np.round(ahgtn_pred_f[start_tl:end_tl, 2, ho_idx], 1).tolist(),
        "ha_flow_5m": np.round(ha_f[start_tl:end_tl, 0, ho_idx], 1).tolist(),
        "true_cong_5m": y_te_c[start_tl:end_tl, 0, ho_idx].tolist(),
        "pred_cong_5m": np.argmax(ahgtn_pred_p[start_tl:end_tl, 0, ho_idx], axis=-1).tolist(),
        "incident_flag": np.round(ds.features[t_arr[start_tl:end_tl], ho_idx, 13], 2).tolist(),
        "rain_intensity": np.round(ds.features[t_arr[start_tl:end_tl], ho_idx, 12], 2).tolist(),
    }
    (out_dir / "sample_timeline.json").write_text(json.dumps(timeline, indent=2), encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Summary print
    print("\n=== TEST SET SUMMARY (Overall across 5, 10, 15 min) ===")
    print(f"{'Model':<24} {'MAE':>7} {'RMSE':>7} {'WAPE%':>7} {'R2':>7} {'Acc':>7} {'Mac-F1':>7}")
    print("-" * 70)
    for mname, mres in results["models"].items():
        rg = mres["overall"]["regression"]
        cl = mres["overall"]["classification"]
        print(f"{mname:<24} {rg['mae']:>7.2f} {rg['rmse']:>7.2f} {rg['wape_pct']:>7.2f} "
              f"{rg['r2']:>7.4f} {cl['accuracy']:>7.4f} {cl['macro_f1']:>7.4f}")
    print("\nSaved results to outputs/results.json and checkpoint to outputs/checkpoints/ahgtn_best.npz")
    return results


if __name__ == "__main__":
    run_all()
