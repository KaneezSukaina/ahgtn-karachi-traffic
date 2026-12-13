"""Physics-inspired University Road (Karachi) heterogeneous traffic corridor simulator.

Generates 5-minute aggregated multi-node time-series data matching the feature schema
produced by `src/vision/feature_extractor.py`. Explicitly documented as a synthetic
pilot benchmark for reproducible evaluation prior to formal Karachi CCTV access.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


VEHICLE_CLASSES = ["motorcycle", "car", "bus_minibus", "truck", "rickshaw"]

# Feature ordering per node and time step (total F = 14)
FEATURE_NAMES = [
    "motorcycle_count",
    "car_count",
    "bus_minibus_count",
    "truck_count",
    "rickshaw_count",
    "total_flow",
    "pcu_flow",
    "occupancy",
    "queue_proxy",
    "sin_tod",
    "cos_tod",
    "is_weekend",
    "rain_intensity",
    "incident_flag",
]

# Passenger Car Unit (PCU) weights adapted for mixed South Asian urban traffic
PCU_WEIGHTS = np.array([0.45, 1.00, 2.50, 3.00, 0.85], dtype=np.float32)


@dataclass
class CorridorDataset:
    """Container for simulated corridor tensors and metadata."""

    features: np.ndarray          # (T, N, F)
    flow_target: np.ndarray       # (T, N) total_flow (veh / 5 min)
    congestion_target: np.ndarray # (T, N) class in {0, 1, 2}
    physical_adj: np.ndarray      # (N, N) row-normalized directed + reverse spillback
    raw_dist_adj: np.ndarray      # (N, N) symmetric distance-weighted connectivity
    timestamps_min: np.ndarray    # (T,) minutes from day 0 00:00
    camera_meta: List[Dict]
    feature_names: List[str]
    incidents: List[Dict]
    config: Dict


def build_physical_graph(camera_meta: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
    """Build directed physical road adjacency and symmetric distance matrix.

    Uses Haversine distances between consecutive University Road junctions.
    Includes both downstream travel links (weight 1.0) and upstream queue
    spillback links (weight 0.65), plus self-loops.
    """
    n = len(camera_meta)
    dist = np.zeros((n, n), dtype=np.float32)
    adj = np.zeros((n, n), dtype=np.float32)

    def haversine_km(a: Dict, b: Dict) -> float:
        r = 6371.0
        p1, p2 = math.radians(a["lat"]), math.radians(b["lat"])
        dp = math.radians(b["lat"] - a["lat"])
        dl = math.radians(b["lon"] - a["lon"])
        s = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        return 2 * r * math.asin(min(1.0, math.sqrt(s)))

    for i in range(n):
        adj[i, i] = 1.0
        for j in range(n):
            if i != j:
                dist[i, j] = haversine_km(camera_meta[i], camera_meta[j])

    for i in range(n - 1):
        d = max(dist[i, i + 1], 0.5)
        w = float(np.exp(-0.35 * d))
        adj[i + 1, i] = w          # downstream propagation: i -> i+1
        adj[i, i + 1] = 0.65 * w   # upstream queue spillback: i+1 -> i

    # Row-normalize so each node aggregates a convex combination of neighbors
    row_sum = adj.sum(axis=1, keepdims=True)
    adj_norm = adj / np.maximum(row_sum, 1e-6)
    return adj_norm.astype(np.float32), dist.astype(np.float32)


def _diurnal_profile(hour: float, is_weekend: bool, node_idx: int) -> float:
    """Karachi arterial demand curve with distinct AM/PM academic & commuter peaks."""
    if not is_weekend:
        am_peak = 0.95 * math.exp(-0.5 * ((hour - (8.3 + 0.08 * node_idx)) / 1.45) ** 2)
        midday = 0.36 * math.exp(-0.5 * ((hour - 13.5) / 2.2) ** 2)
        pm_peak = 1.08 * math.exp(-0.5 * ((hour - (17.9 - 0.06 * node_idx)) / 1.85) ** 2)
        late = 0.25 * math.exp(-0.5 * ((hour - 21.0) / 1.5) ** 2)
        base = 0.14 + am_peak + midday + pm_peak + late
    else:
        brunch = 0.42 * math.exp(-0.5 * ((hour - 12.2) / 2.4) ** 2)
        evening = 0.72 * math.exp(-0.5 * ((hour - 19.2) / 2.1) ** 2)
        base = 0.12 + brunch + evening
    return float(base)


def generate_corridor_dataset(config_path: str | Path, save_npz: bool = True) -> CorridorDataset:
    """Generate deterministic multi-node heterogeneous traffic data."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    rng = np.random.default_rng(cfg["seed"])

    cameras = cfg["cameras"]
    n_nodes = len(cameras)
    bin_min = int(cfg["time_bin_minutes"])
    steps_per_day = (24 * 60) // bin_min
    num_days = int(cfg["num_days"])
    t_total = steps_per_day * num_days

    adj_norm, dist_mat = build_physical_graph(cameras)

    # Subtle non-local coupling (adaptive graph ground-truth signal):
    # CAM-01 (Jail) and CAM-04 (NIPA) share commuter surges; CAM-02 and CAM-06 share transit waves.
    hidden_coupling = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    hidden_coupling[3, 0] = 0.26
    hidden_coupling[0, 3] = 0.18
    hidden_coupling[5, 1] = 0.22
    hidden_coupling[1, 5] = 0.16
    hidden_coupling[4, 2] = 0.15

    # Node-specific heterogeneous vehicle share priors:
    # [motorcycle, car, bus_minibus, truck, rickshaw]
    class_priors = np.array(
        [
            [0.37, 0.31, 0.08, 0.06, 0.18],  # Jail Chowrangi
            [0.39, 0.28, 0.11, 0.04, 0.18],  # Hassan Square
            [0.41, 0.25, 0.10, 0.03, 0.21],  # Bait-ul-Mukarram
            [0.40, 0.26, 0.11, 0.05, 0.18],  # NIPA Chowrangi
            [0.38, 0.30, 0.09, 0.05, 0.18],  # Safari Park
            [0.43, 0.27, 0.12, 0.02, 0.16],  # NED / KU Gate
        ],
        dtype=np.float32,
    )
    capacities = np.array([c["capacity_vpm"] * bin_min for c in cameras], dtype=np.float32)

    # Weather (Karachi monsoon-style intermittent rain bursts)
    rain = np.zeros(t_total, dtype=np.float32)
    rain_events = [
        (3 * steps_per_day + int(16.5 * 60 / bin_min), 38, 0.85),
        (9 * steps_per_day + int(8.0 * 60 / bin_min), 28, 0.65),
        (17 * steps_per_day + int(17.5 * 60 / bin_min), 42, 0.90),
        (24 * steps_per_day + int(14.0 * 60 / bin_min), 30, 0.72),
    ]
    for start, dur, amp in rain_events:
        if start < t_total:
            end = min(t_total, start + dur)
            x = np.linspace(0, math.pi, end - start)
            rain[start:end] = np.maximum(rain[start:end], amp * np.sin(x).astype(np.float32))

    # Documented corridor incidents (bottlenecks / roadworks / stalled buses)
    incident_flag = np.zeros((t_total, n_nodes), dtype=np.float32)
    incident_specs = [
        {"day": 2, "hour": 17.5, "dur_bins": 16, "node": 3, "severity": 0.90, "type": "Stalled bus near NIPA"},
        {"day": 6, "hour": 9.0, "dur_bins": 12, "node": 1, "severity": 0.72, "type": "Minor fender-bender at Hassan Sq."},
        {"day": 11, "hour": 18.0, "dur_bins": 20, "node": 2, "severity": 0.85, "type": "Lane obstruction near Bait-ul-Mukarram"},
        {"day": 15, "hour": 13.0, "dur_bins": 14, "node": 4, "severity": 0.68, "type": "Roadwork narrowing at Safari Park"},
        {"day": 21, "hour": 17.2, "dur_bins": 18, "node": 3, "severity": 0.92, "type": "Peak-hour breakdown at NIPA Chowrangi"},
        {"day": 25, "hour": 8.8, "dur_bins": 15, "node": 5, "severity": 0.75, "type": "Entry queue surge at NED/KU Gate"},
        {"day": 26, "hour": 18.2, "dur_bins": 16, "node": 3, "severity": 0.88, "type": "Signal outage simulation at NIPA"},
    ]
    for spec in incident_specs:
        s = spec["day"] * steps_per_day + int(spec["hour"] * 60 / bin_min)
        e = min(t_total, s + spec["dur_bins"])
        if s < t_total:
            incident_flag[s:e, spec["node"]] = spec["severity"]

    features = np.zeros((t_total, n_nodes, len(FEATURE_NAMES)), dtype=np.float32)
    flow_target = np.zeros((t_total, n_nodes), dtype=np.float32)
    congestion_target = np.zeros((t_total, n_nodes), dtype=np.int64)
    timestamps_min = np.arange(t_total, dtype=np.int32) * bin_min

    # Dynamic state variables for realistic temporal persistence & spillback
    prev_occ = np.full(n_nodes, 0.20, dtype=np.float32)
    prev_queue = np.full(n_nodes, 0.12, dtype=np.float32)
    prev_demand = np.full(n_nodes, 0.22, dtype=np.float32)
    ar_noise = np.zeros(n_nodes, dtype=np.float32)

    low_thr = float(cfg["congestion_thresholds"]["free_flow_max"])
    high_thr = float(cfg["congestion_thresholds"]["moderate_max"])

    for t in range(t_total):
        day = t // steps_per_day
        tod_bin = t % steps_per_day
        hour = (tod_bin * bin_min) / 60.0
        # Karachi weekend: Saturday (5) & Sunday (6)
        dow = day % 7
        is_weekend = 1.0 if dow in (5, 6) else 0.0
        sin_tod = math.sin(2.0 * math.pi * hour / 24.0)
        cos_tod = math.cos(2.0 * math.pi * hour / 24.0)
        r_t = float(rain[t])

        # Exogenous demand + correlated AR(1) fluctuation
        base_demand = np.array(
            [_diurnal_profile(hour, bool(is_weekend), i) for i in range(n_nodes)],
            dtype=np.float32,
        )
        # Spatial shock propagation + hidden non-local coupling
        ar_noise = 0.72 * ar_noise + rng.normal(0.0, 0.055, size=n_nodes).astype(np.float32)
        phys_prop = adj_norm @ prev_demand
        hidden_prop = hidden_coupling @ prev_occ
        demand_raw = (
            0.52 * base_demand
            + 0.30 * phys_prop
            + 0.14 * hidden_prop
            + 0.08 * r_t
            + ar_noise
        )
        demand = np.clip(demand_raw, 0.08, 1.38)

        # Effective capacity drops during rain & local incidents
        inc_t = incident_flag[t]
        cap_eff = capacities * np.clip(1.0 - 0.16 * r_t - 0.38 * inc_t, 0.38, 1.0)

        # Occupancy and queue spillback evolve with flow vs. effective capacity
        inflow_ratio = demand * (capacities / np.maximum(cap_eff, 1.0))
        spill_from_down = np.zeros(n_nodes, dtype=np.float32)
        for i in range(n_nodes - 1):
            spill_from_down[i] = 0.24 * max(0.0, prev_queue[i + 1] - 0.42)

        occ = np.clip(
            0.48 * prev_occ + 0.44 * np.tanh(1.18 * inflow_ratio) + spill_from_down + rng.normal(0, 0.025, n_nodes),
            0.05,
            0.99,
        )
        queue = np.clip(
            0.54 * prev_queue + 0.56 * np.maximum(0.0, occ - 0.32) + 0.26 * inc_t + 0.15 * r_t + spill_from_down * 0.65,
            0.02,
            1.00,
        )

        # Throughput exhibits fundamental diagram drop when severely congested
        cong_penalty = np.where(occ > 0.72, 1.0 - 0.42 * (occ - 0.72) / 0.28, 1.0)
        total_flow = np.clip(demand * cap_eff * cong_penalty + rng.normal(0, 6.0, n_nodes), 12.0, capacities * 1.15)

        for i in range(n_nodes):
            # Shift class mix slightly by time of day (more trucks late night, more bikes in peak)
            p = class_priors[i].copy()
            if 22.0 <= hour or hour <= 5.5:
                p[3] += 0.08  # freight trucks overnight
                p[0] -= 0.05
            elif 7.5 <= hour <= 10.5 or 16.5 <= hour <= 20.0:
                p[0] += 0.04  # motorcycle surge in rush hour
                p[3] -= 0.02
            if r_t > 0.35:
                p[0] -= 0.06  # fewer motorcycles in heavy rain
                p[1] += 0.04
                p[4] += 0.02
            p = np.clip(p, 0.01, None)
            p /= p.sum()

            counts = np.round(total_flow[i] * p).astype(np.float32)
            # Slight count noise matching CCTV detector occlusion jitter
            counts = np.maximum(0.0, counts + rng.normal(0.0, 1.2, size=5)).astype(np.float32)
            tot_c = float(counts.sum())
            pcu_c = float(np.dot(counts, PCU_WEIGHTS))

            features[t, i, 0:5] = counts
            features[t, i, 5] = tot_c
            features[t, i, 6] = pcu_c
            features[t, i, 7] = float(occ[i])
            features[t, i, 8] = float(queue[i])
            features[t, i, 9] = sin_tod
            features[t, i, 10] = cos_tod
            features[t, i, 11] = is_weekend
            features[t, i, 12] = r_t
            features[t, i, 13] = float(inc_t[i])

            flow_target[t, i] = tot_c
            # Congestion index combines occupancy & queue proxy (documented corridor rule)
            c_idx = 0.58 * float(occ[i]) + 0.42 * float(queue[i])
            if c_idx < low_thr:
                congestion_target[t, i] = 0
            elif c_idx < high_thr:
                congestion_target[t, i] = 1
            else:
                congestion_target[t, i] = 2

        prev_occ = occ
        prev_queue = queue
        prev_demand = demand

    if save_npz:
        out_path = Path(config_path).resolve().parent.parent / "data" / "university_road_sim.npz"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            features=features,
            flow_target=flow_target,
            congestion_target=congestion_target,
            physical_adj=adj_norm,
            raw_dist_adj=dist_mat,
            timestamps_min=timestamps_min,
        )

    return CorridorDataset(
        features=features,
        flow_target=flow_target,
        congestion_target=congestion_target,
        physical_adj=adj_norm,
        raw_dist_adj=dist_mat,
        timestamps_min=timestamps_min,
        camera_meta=cameras,
        feature_names=FEATURE_NAMES,
        incidents=incident_specs,
        config=cfg,
    )


def create_windowed_splits(
    dataset: CorridorDataset,
    window_steps: int = 12,
    horizons: List[int] = (1, 2, 3),
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Dict:
    """Create leak-free chronological sliding windows normalized on train split ONLY."""
    features = dataset.features
    flow = dataset.flow_target
    cong = dataset.congestion_target
    t_total, n_nodes, n_feat = features.shape
    max_h = max(horizons)

    n_samples = t_total - window_steps - max_h + 1
    x_all = np.zeros((n_samples, window_steps, n_nodes, n_feat), dtype=np.float32)
    y_flow = np.zeros((n_samples, len(horizons), n_nodes), dtype=np.float32)
    y_cong = np.zeros((n_samples, len(horizons), n_nodes), dtype=np.int64)
    sample_t = np.zeros(n_samples, dtype=np.int32)

    for idx in range(n_samples):
        t_end = idx + window_steps
        x_all[idx] = features[idx:t_end]
        sample_t[idx] = t_end - 1
        for hi, h in enumerate(horizons):
            y_flow[idx, hi] = flow[t_end + h - 1]
            y_cong[idx, hi] = cong[t_end + h - 1]

    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)

    # Gap equals max_h to prevent target overlap across chronological boundaries
    gap = max_h
    tr_end = n_train
    va_start = tr_end + gap
    va_end = va_start + n_val
    te_start = va_end + gap

    # Fit z-score normalization on training observations ONLY
    feat_mean = x_all[:tr_end].mean(axis=(0, 1, 2), keepdims=True)
    feat_std = np.maximum(x_all[:tr_end].std(axis=(0, 1, 2), keepdims=True), 1e-5)

    flow_mean = float(y_flow[:tr_end].mean())
    flow_std = float(max(y_flow[:tr_end].std(), 1e-5))

    def pack(s: int, e: int) -> Dict:
        return {
            "x": ((x_all[s:e] - feat_mean) / feat_std).astype(np.float32),
            "x_raw": x_all[s:e].astype(np.float32),
            "y_flow": y_flow[s:e].astype(np.float32),
            "y_flow_norm": ((y_flow[s:e] - flow_mean) / flow_std).astype(np.float32),
            "y_cong": y_cong[s:e].astype(np.int64),
            "sample_t": sample_t[s:e],
        }

    return {
        "train": pack(0, tr_end),
        "val": pack(va_start, va_end),
        "test": pack(te_start, n_samples),
        "feat_mean": feat_mean.squeeze().astype(np.float32),
        "feat_std": feat_std.squeeze().astype(np.float32),
        "flow_mean": flow_mean,
        "flow_std": flow_std,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent.parent
    ds = generate_corridor_dataset(root / "configs" / "corridor_config.json", save_npz=True)
    print(f"Generated University Road dataset: features={ds.features.shape}, "
          f"congestion dist={np.bincount(ds.congestion_target.ravel()).tolist()}")
