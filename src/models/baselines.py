"""Baseline forecasting models for controlled Karachi corridor benchmarking.

Includes:
  - HistoricalAverageBaseline: recurring time-of-day + weekend pattern lookup
  - RidgeMLBaseline: conventional ML model on flattened lag & context features
    (ridge regression for flow + linear softmax classifier for congestion)
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


class HistoricalAverageBaseline:
    """Seasonal-naive lookup grouped by (is_weekend, time_of_day_bin)."""

    def __init__(self, steps_per_day: int = 288) -> None:
        self.steps_per_day = steps_per_day
        self.flow_table: Dict[Tuple[int, int], np.ndarray] = {}
        self.cong_table: Dict[Tuple[int, int], np.ndarray] = {}
        self.global_flow = None
        self.global_cong = None

    def fit(self, x_raw: np.ndarray, y_flow: np.ndarray, y_cong: np.ndarray, sample_t: np.ndarray) -> None:
        n_nodes = y_flow.shape[2]
        n_hz = y_flow.shape[1]
        self.global_flow = y_flow.mean(axis=0)
        self.global_cong = np.zeros((n_hz, n_nodes, 3), dtype=np.float32)
        for h in range(n_hz):
            for n in range(n_nodes):
                cnt = np.bincount(y_cong[:, h, n], minlength=3).astype(np.float32)
                self.global_cong[h, n] = cnt / max(cnt.sum(), 1.0)

        buckets_f: Dict[Tuple[int, int], list] = {}
        buckets_c: Dict[Tuple[int, int], list] = {}
        for i in range(len(sample_t)):
            t_cur = int(sample_t[i])
            tod = (t_cur % self.steps_per_day) // 3  # 15-min bucket for stable mean
            wk = int(round(float(x_raw[i, -1, 0, 11])))
            key = (wk, tod)
            buckets_f.setdefault(key, []).append(y_flow[i])
            buckets_c.setdefault(key, []).append(y_cong[i])

        for key, vals in buckets_f.items():
            self.flow_table[key] = np.mean(vals, axis=0).astype(np.float32)
            c_arr = np.array(buckets_c[key])
            probs = np.zeros((n_hz, n_nodes, 3), dtype=np.float32)
            for h in range(n_hz):
                for n in range(n_nodes):
                    cnt = np.bincount(c_arr[:, h, n], minlength=3).astype(np.float32)
                    probs[h, n] = cnt / max(cnt.sum(), 1.0)
            self.cong_table[key] = probs

    def predict(self, x_raw: np.ndarray, sample_t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = len(sample_t)
        n_hz, n_nodes = self.global_flow.shape
        out_f = np.zeros((n, n_hz, n_nodes), dtype=np.float32)
        out_p = np.zeros((n, n_hz, n_nodes, 3), dtype=np.float32)
        for i in range(n):
            t_cur = int(sample_t[i])
            tod = (t_cur % self.steps_per_day) // 3
            wk = int(round(float(x_raw[i, -1, 0, 11])))
            key = (wk, tod)
            out_f[i] = self.flow_table.get(key, self.global_flow)
            out_p[i] = self.cong_table.get(key, self.global_cong)
        return out_f, out_p


class RidgeMLBaseline:
    """Conventional tabular ML baseline operating per node on temporal lags + context."""

    def __init__(self, alpha: float = 12.0, num_classes: int = 3) -> None:
        self.alpha = alpha
        self.num_classes = num_classes
        self.w_flow: np.ndarray | None = None
        self.w_cls: np.ndarray | None = None

    def _featurize(self, x: np.ndarray) -> np.ndarray:
        # Use last 4 lag steps + mean/std over window for each node independently
        # x: (B, T, N, F) -> returns (B*N, D)
        b, t, n, f = x.shape
        last4 = np.transpose(x[:, -4:, :, :], (0, 2, 1, 3)).reshape(b * n, 4 * f)
        w_mean = np.transpose(x.mean(axis=1), (0, 1, 2)).reshape(b * n, f)
        w_std = np.transpose(x.std(axis=1), (0, 1, 2)).reshape(b * n, f)
        bias = np.ones((b * n, 1), dtype=np.float32)
        return np.concatenate([last4, w_mean, w_std, bias], axis=1).astype(np.float32)

    def fit(self, x: np.ndarray, y_flow_norm: np.ndarray, y_cong: np.ndarray) -> None:
        b, n_hz, n_nodes = y_flow_norm.shape
        xf = self._featurize(x)
        d = xf.shape[1]
        reg = self.alpha * np.eye(d, dtype=np.float32)
        reg[-1, -1] = 0.0  # do not regularize intercept

        # Closed-form ridge solve
        xtx_inv = np.linalg.solve(xf.T @ xf + reg, xf.T)
        yf = np.transpose(y_flow_norm, (0, 2, 1)).reshape(b * n_nodes, n_hz)
        self.w_flow = (xtx_inv @ yf).astype(np.float32)

        # One-vs-rest ridge probability approximation for congestion state
        yc = np.transpose(y_cong, (0, 2, 1)).reshape(b * n_nodes, n_hz)
        y_oh = np.eye(self.num_classes, dtype=np.float32)[yc].reshape(b * n_nodes, n_hz * self.num_classes)
        self.w_cls = (xtx_inv @ y_oh).astype(np.float32)

    def predict(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        b, _, n_nodes, _ = x.shape
        n_hz = self.w_flow.shape[1]
        xf = self._featurize(x)
        pf = (xf @ self.w_flow).reshape(b, n_nodes, n_hz)
        pf = np.transpose(pf, (0, 2, 1))

        pc = (xf @ self.w_cls).reshape(b, n_nodes, n_hz, self.num_classes)
        pc = np.transpose(pc, (0, 2, 1, 3))
        # Convert ridge scores to valid probability distribution
        pc = pc - np.max(pc, axis=-1, keepdims=True)
        e = np.exp(3.0 * pc)
        probs = e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-8)
        return pf.astype(np.float32), probs.astype(np.float32)
