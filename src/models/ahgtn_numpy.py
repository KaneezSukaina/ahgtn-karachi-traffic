"""Adaptive Heterogeneous Graph-Temporal Network (AHGTN) — Pure NumPy Engine.

Implements the complete proposed architecture with analytical backpropagation and Adam:
  1. Physical road-graph spatial mixing (directed arterial + upstream spillback)
  2. Learnable adaptive graph via factorized node embeddings E1, E2
  3. Temporal Convolutional Network (multi-lag weighted causal convolution)
  4. Gated Recurrent Unit (GRU) sequential encoder
  5. Learnable gated fusion over physical, adaptive, temporal, and context streams
  6. Multi-horizon regression (flow) and classification (congestion state) heads

Every architectural block can be toggled for controlled ablation studies.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xs = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(xs)
    return e / np.maximum(e.sum(axis=axis, keepdims=True), 1e-12)


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


@dataclass
class AHGTNConfig:
    num_nodes: int = 6
    num_features: int = 14
    window_steps: int = 12
    num_horizons: int = 3
    num_classes: int = 3
    hidden_dim: int = 24
    adaptive_dim: int = 8
    context_indices: Tuple[int, ...] = (9, 10, 11, 12, 13)
    use_physical_graph: bool = True
    use_adaptive_graph: bool = True
    use_tcn: bool = True
    use_gru: bool = True
    use_context: bool = True
    use_gated_fusion: bool = True
    seed: int = 42


class AHGTNNumPy:
    """Self-contained AHGTN model with exact backprop, Adam, and checkpointing."""

    def __init__(self, cfg: AHGTNConfig) -> None:
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        h = cfg.hidden_dim
        f = cfg.num_features
        n = cfg.num_nodes
        e_dim = cfg.adaptive_dim
        k_hz = cfg.num_horizons
        c_cls = cfg.num_classes
        ctx_len = len(cfg.context_indices)

        def glorot(r: int, c: int, scale: float = 1.0) -> np.ndarray:
            lim = scale * np.sqrt(6.0 / (r + c))
            return rng.uniform(-lim, lim, size=(r, c)).astype(np.float32)

        # Learnable parameters dictionary
        self.params: Dict[str, np.ndarray] = {
            # Input feature projection
            "W_in": glorot(f, h),
            "b_in": np.zeros(h, dtype=np.float32),
            # Causal TCN kernels (kernel=3 over two dilations: 1 and 2)
            "W_tcn1": glorot(3 * h, h, 0.7),
            "b_tcn1": np.zeros(h, dtype=np.float32),
            "W_tcn2": glorot(3 * h, h, 0.7),
            "b_tcn2": np.zeros(h, dtype=np.float32),
            # GRU parameters (operating on temporal representation)
            "W_z": glorot(h + h, h, 0.7),
            "b_z": np.zeros(h, dtype=np.float32),
            "W_r": glorot(h + h, h, 0.7),
            "b_r": np.zeros(h, dtype=np.float32),
            "W_h": glorot(h + h, h, 0.7),
            "b_h": np.zeros(h, dtype=np.float32),
            # Physical graph projection
            "W_phys": glorot(h, h, 0.8),
            "b_phys": np.zeros(h, dtype=np.float32),
            # Adaptive graph embeddings & projection
            "E1": rng.normal(0.0, 0.35, size=(n, e_dim)).astype(np.float32),
            "E2": rng.normal(0.0, 0.35, size=(n, e_dim)).astype(np.float32),
            "W_adp": glorot(h, h, 0.8),
            "b_adp": np.zeros(h, dtype=np.float32),
            # Context encoder (time-of-day, weekend, rain, incident)
            "W_ctx": glorot(ctx_len, h, 0.7),
            "b_ctx": np.zeros(h, dtype=np.float32),
            # Learnable gated fusion (4 streams -> 4 soft attention weights per node/feature)
            "W_gate": glorot(4 * h, 4, 0.6),
            "b_gate": np.zeros(4, dtype=np.float32),
            # Final readout MLP
            "W_out": glorot(h, h, 0.9),
            "b_out": np.zeros(h, dtype=np.float32),
            # Multi-horizon regression head: (h, k_hz)
            "W_reg": glorot(h, k_hz, 0.8),
            "b_reg": np.zeros(k_hz, dtype=np.float32),
            # Multi-horizon congestion classification head: (h, k_hz * c_cls)
            "W_cls": glorot(h, k_hz * c_cls, 0.8),
            "b_cls": np.zeros(k_hz * c_cls, dtype=np.float32),
        }

        # Adam optimizer state
        self.m: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step_count = 0

    def adaptive_adjacency(self) -> np.ndarray:
        """Compute current learned adaptive adjacency matrix A_adp of shape (N, N)."""
        raw = self.params["E1"] @ self.params["E2"].T
        return _softmax(_relu(raw), axis=-1).astype(np.float32)

    def _mask_input(self, x: np.ndarray) -> np.ndarray:
        if self.cfg.use_context:
            return x
        xm = x.copy()
        for idx in self.cfg.context_indices:
            xm[:, :, :, idx] = 0.0
        return xm

    def forward(
        self, x: np.ndarray, physical_adj: np.ndarray, return_cache: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, Optional[Dict]]:
        """Forward pass.

        Args:
            x: Input tensor (B, T, N, F)
            physical_adj: Physical normalized road graph (N, N)
        Returns:
            flow_pred: (B, H, N) normalized flow forecasts
            cong_logits: (B, H, N, C) congestion class logits
            cache: optional intermediates for backpropagation & XAI
        """
        cfg = self.cfg
        p = self.params
        xm = self._mask_input(x)
        bsz, t_len, n_nodes, _ = xm.shape
        h_dim = cfg.hidden_dim

        # 1. Input projection: (B, T, N, H)
        z_in = np.einsum("btnf,fh->btnh", xm, p["W_in"]) + p["b_in"]
        h_in = np.tanh(z_in)

        # 2. Temporal Convolutional Network (two causal dilated blocks)
        tcn1_in_list = []
        tcn1_pre = np.zeros_like(h_in)
        h_tcn1 = h_in
        if cfg.use_tcn:
            h_tcn1 = np.zeros_like(h_in)
            for t in range(t_len):
                s0 = h_in[:, max(0, t - 2)]
                s1 = h_in[:, max(0, t - 1)]
                s2 = h_in[:, t]
                cat = np.concatenate([s0, s1, s2], axis=-1)
                tcn1_in_list.append(cat)
                pre = cat @ p["W_tcn1"] + p["b_tcn1"]
                tcn1_pre[:, t] = pre
                h_tcn1[:, t] = np.tanh(pre) + 0.5 * h_in[:, t]

        tcn2_in_list = []
        tcn2_pre = np.zeros_like(h_in)
        h_tcn2 = h_tcn1
        if cfg.use_tcn:
            h_tcn2 = np.zeros_like(h_in)
            for t in range(t_len):
                s0 = h_tcn1[:, max(0, t - 4)]
                s1 = h_tcn1[:, max(0, t - 2)]
                s2 = h_tcn1[:, t]
                cat = np.concatenate([s0, s1, s2], axis=-1)
                tcn2_in_list.append(cat)
                pre = cat @ p["W_tcn2"] + p["b_tcn2"]
                tcn2_pre[:, t] = pre
                h_tcn2[:, t] = np.tanh(pre) + 0.5 * h_tcn1[:, t]

        # 3. GRU sequential encoder (last 6 steps for crisp efficiency & low vanishing)
        gru_start = max(0, t_len - 6)
        gru_cache = []
        h_temp = h_tcn2[:, -1]  # fallback if GRU ablated
        if cfg.use_gru:
            h_g = np.zeros((bsz, n_nodes, h_dim), dtype=np.float32)
            for t in range(gru_start, t_len):
                xt = h_tcn2[:, t]
                hx = np.concatenate([h_g, xt], axis=-1)
                z_gate = _sigmoid(hx @ p["W_z"] + p["b_z"])
                r_gate = _sigmoid(hx @ p["W_r"] + p["b_r"])
                rx = np.concatenate([r_gate * h_g, xt], axis=-1)
                cand = np.tanh(rx @ p["W_h"] + p["b_h"])
                h_new = (1.0 - z_gate) * h_g + z_gate * cand
                gru_cache.append((t, h_g, xt, hx, z_gate, r_gate, rx, cand, h_new))
                h_g = h_new
            h_temp = h_g

        # 4. Physical graph spatial propagation
        if cfg.use_physical_graph:
            phys_agg = np.einsum("ij,bjh->bih", physical_adj, h_temp)
            h_phys = np.tanh(phys_agg @ p["W_phys"] + p["b_phys"])
        else:
            phys_agg = np.zeros_like(h_temp)
            h_phys = np.zeros_like(h_temp)

        # 5. Adaptive data-driven graph spatial propagation
        a_adp_raw = p["E1"] @ p["E2"].T
        a_adp_relu = _relu(a_adp_raw)
        a_adp = _softmax(a_adp_relu, axis=-1)
        if cfg.use_adaptive_graph:
            adp_agg = np.einsum("ij,bjh->bih", a_adp, h_temp)
            h_adp = np.tanh(adp_agg @ p["W_adp"] + p["b_adp"])
        else:
            adp_agg = np.zeros_like(h_temp)
            h_adp = np.zeros_like(h_temp)

        # 6. Context stream (latest observation context features)
        ctx_x = xm[:, -1, :, list(cfg.context_indices)]
        # np.ndarray advanced indexing puts indexed dim first -> transpose to (B, N, Ctx)
        if ctx_x.shape[0] != bsz:
            ctx_x = np.transpose(ctx_x, (1, 2, 0))
        if cfg.use_context:
            h_ctx = np.tanh(ctx_x @ p["W_ctx"] + p["b_ctx"])
        else:
            h_ctx = np.zeros_like(h_temp)

        # 7. Learnable Gated Fusion across 4 streams
        streams = np.stack([h_temp, h_phys, h_adp, h_ctx], axis=2)  # (B, N, 4, H)
        gate_cat = np.concatenate([h_temp, h_phys, h_adp, h_ctx], axis=-1)  # (B, N, 4H)
        if cfg.use_gated_fusion:
            gate_logits = gate_cat @ p["W_gate"] + p["b_gate"]  # (B, N, 4)
            gate_w = _softmax(gate_logits, axis=-1)
        else:
            gate_w = np.full((bsz, n_nodes, 4), 0.25, dtype=np.float32)

        h_fused = np.einsum("bnk,bnkh->bnh", gate_w, streams)
        h_out = np.tanh(h_fused @ p["W_out"] + p["b_out"]) + 0.35 * h_temp

        # 8. Multi-horizon regression & classification heads
        flow_raw = h_out @ p["W_reg"] + p["b_reg"]          # (B, N, H_hz)
        flow_pred = np.transpose(flow_raw, (0, 2, 1))       # (B, H_hz, N)

        cls_raw = h_out @ p["W_cls"] + p["b_cls"]           # (B, N, H_hz * C)
        cls_raw = cls_raw.reshape(bsz, n_nodes, cfg.num_horizons, cfg.num_classes)
        cong_logits = np.transpose(cls_raw, (0, 2, 1, 3))   # (B, H_hz, N, C)

        cache = None
        if return_cache:
            cache = {
                "xm": xm,
                "h_in": h_in,
                "tcn1_in_list": tcn1_in_list,
                "h_tcn1": h_tcn1,
                "tcn2_in_list": tcn2_in_list,
                "h_tcn2": h_tcn2,
                "gru_cache": gru_cache,
                "h_temp": h_temp,
                "physical_adj": physical_adj,
                "phys_agg": phys_agg,
                "h_phys": h_phys,
                "a_adp_raw": a_adp_raw,
                "a_adp_relu": a_adp_relu,
                "a_adp": a_adp,
                "adp_agg": adp_agg,
                "h_adp": h_adp,
                "ctx_x": ctx_x,
                "h_ctx": h_ctx,
                "streams": streams,
                "gate_cat": gate_cat,
                "gate_w": gate_w,
                "h_fused": h_fused,
                "h_out": h_out,
            }
        return flow_pred, cong_logits, cache

    def backward_and_loss(
        self,
        cache: Dict,
        flow_pred: np.ndarray,
        cong_logits: np.ndarray,
        y_flow_norm: np.ndarray,
        y_cong: np.ndarray,
        class_weights: np.ndarray,
        cls_loss_weight: float = 0.45,
        weight_decay: float = 0.0005,
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        """Compute joint Huber/MSE + weighted CE loss and exact parameter gradients."""
        cfg = self.cfg
        p = self.params
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        bsz, n_hz, n_nodes = flow_pred.shape
        denom = float(bsz * n_hz * n_nodes)

        # Flow MSE loss (normalized scale)
        diff = flow_pred - y_flow_norm
        reg_loss = 0.5 * float(np.mean(diff ** 2))
        d_flow = (diff / denom).astype(np.float32)  # (B, H, N)
        d_flow_raw = np.transpose(d_flow, (0, 2, 1))  # (B, N, H)

        # Weighted cross-entropy loss for congestion classification
        probs = _softmax(cong_logits, axis=-1)
        y_onehot = np.eye(cfg.num_classes, dtype=np.float32)[y_cong]
        w_sample = class_weights[y_cong].astype(np.float32)  # (B, H, N)
        eps = 1e-7
        ce_elem = -np.sum(y_onehot * np.log(np.clip(probs, eps, 1.0)), axis=-1)
        cls_loss = float(np.mean(ce_elem * w_sample))

        d_logits = (probs - y_onehot) * (w_sample[..., None] / denom) * cls_loss_weight
        d_cls_raw = np.transpose(d_logits, (0, 2, 1, 3)).reshape(
            bsz, n_nodes, n_hz * cfg.num_classes
        )

        # Head gradients
        h_out = cache["h_out"]
        grads["W_reg"] = np.einsum("bnh,bnk->hk", h_out, d_flow_raw)
        grads["b_reg"] = d_flow_raw.sum(axis=(0, 1))
        grads["W_cls"] = np.einsum("bnh,bnk->hk", h_out, d_cls_raw)
        grads["b_cls"] = d_cls_raw.sum(axis=(0, 1))

        d_h_out = d_flow_raw @ p["W_reg"].T + d_cls_raw @ p["W_cls"].T

        # Readout MLP backprop (with 0.35 residual from h_temp)
        h_out_base = np.tanh(cache["h_fused"] @ p["W_out"] + p["b_out"])
        d_pre_out = d_h_out * (1.0 - h_out_base ** 2)
        grads["W_out"] = np.einsum("bnh,bng->hg", cache["h_fused"], d_pre_out)
        grads["b_out"] = d_pre_out.sum(axis=(0, 1))
        d_h_fused = d_pre_out @ p["W_out"].T
        d_h_temp = 0.35 * d_h_out

        # Gated fusion backprop
        gate_w = cache["gate_w"]
        streams = cache["streams"]
        d_streams = d_h_fused[:, :, None, :] * gate_w[..., None]
        if cfg.use_gated_fusion:
            d_gate_w = np.sum(d_h_fused[:, :, None, :] * streams, axis=-1)
            dot_gw = np.sum(d_gate_w * gate_w, axis=-1, keepdims=True)
            d_gate_logits = gate_w * (d_gate_w - dot_gw)
            grads["W_gate"] = np.einsum("bni,bnk->ik", cache["gate_cat"], d_gate_logits)
            grads["b_gate"] = d_gate_logits.sum(axis=(0, 1))
            d_gate_cat = d_gate_logits @ p["W_gate"].T
            h_dim = cfg.hidden_dim
            d_h_temp = d_h_temp + d_gate_cat[:, :, 0:h_dim]
            d_h_phys = d_streams[:, :, 1, :] + d_gate_cat[:, :, h_dim : 2 * h_dim]
            d_h_adp = d_streams[:, :, 2, :] + d_gate_cat[:, :, 2 * h_dim : 3 * h_dim]
            d_h_ctx = d_streams[:, :, 3, :] + d_gate_cat[:, :, 3 * h_dim : 4 * h_dim]
        else:
            d_h_phys = d_streams[:, :, 1, :]
            d_h_adp = d_streams[:, :, 2, :]
            d_h_ctx = d_streams[:, :, 3, :]
        d_h_temp = d_h_temp + d_streams[:, :, 0, :]

        # Context branch backprop
        if cfg.use_context:
            d_pre_ctx = d_h_ctx * (1.0 - cache["h_ctx"] ** 2)
            grads["W_ctx"] = np.einsum("bnc,bnh->ch", cache["ctx_x"], d_pre_ctx)
            grads["b_ctx"] = d_pre_ctx.sum(axis=(0, 1))

        # Adaptive graph backprop (including E1, E2 embeddings!)
        if cfg.use_adaptive_graph:
            d_pre_adp = d_h_adp * (1.0 - cache["h_adp"] ** 2)
            grads["W_adp"] = np.einsum("bni,bnh->ih", cache["adp_agg"], d_pre_adp)
            grads["b_adp"] = d_pre_adp.sum(axis=(0, 1))
            d_adp_agg = d_pre_adp @ p["W_adp"].T
            a_adp = cache["a_adp"]
            d_h_temp = d_h_temp + np.einsum("ij,bih->bjh", a_adp, d_adp_agg)

            # Gradient wrt adaptive adjacency matrix A_adp
            d_a_adp = np.einsum("bih,bjh->ij", d_adp_agg, cache["h_temp"])
            dot_a = np.sum(d_a_adp * a_adp, axis=-1, keepdims=True)
            d_a_relu = a_adp * (d_a_adp - dot_a)
            d_a_raw = d_a_relu * (cache["a_adp_raw"] > 0.0).astype(np.float32)
            grads["E1"] = d_a_raw @ p["E2"]
            grads["E2"] = d_a_raw.T @ p["E1"]

        # Physical graph backprop
        if cfg.use_physical_graph:
            d_pre_phys = d_h_phys * (1.0 - cache["h_phys"] ** 2)
            grads["W_phys"] = np.einsum("bni,bnh->ih", cache["phys_agg"], d_pre_phys)
            grads["b_phys"] = d_pre_phys.sum(axis=(0, 1))
            d_phys_agg = d_pre_phys @ p["W_phys"].T
            d_h_temp = d_h_temp + np.einsum("ij,bih->bjh", cache["physical_adj"], d_phys_agg)

        # GRU backprop through time
        t_len = cache["h_tcn2"].shape[1]
        d_h_tcn2 = np.zeros_like(cache["h_tcn2"])
        if cfg.use_gru:
            d_h_next = d_h_temp
            for t, h_g, xt, hx, z_gate, r_gate, rx, cand, _ in reversed(cache["gru_cache"]):
                d_cand = d_h_next * z_gate * (1.0 - cand ** 2)
                grads["W_h"] += np.einsum("bni,bnj->ij", rx, d_cand)
                grads["b_h"] += d_cand.sum(axis=(0, 1))
                d_rx = d_cand @ p["W_h"].T
                h_dim = cfg.hidden_dim
                d_r_hg = d_rx[:, :, :h_dim]
                d_xt = d_rx[:, :, h_dim:]

                d_z = d_h_next * (cand - h_g) * z_gate * (1.0 - z_gate)
                grads["W_z"] += np.einsum("bni,bnj->ij", hx, d_z)
                grads["b_z"] += d_z.sum(axis=(0, 1))
                d_hx = d_z @ p["W_z"].T

                d_r = d_r_hg * h_g * r_gate * (1.0 - r_gate)
                grads["W_r"] += np.einsum("bni,bnj->ij", hx, d_r)
                grads["b_r"] += d_r.sum(axis=(0, 1))
                d_hx += d_r @ p["W_r"].T

                d_h_tcn2[:, t] += d_xt + d_hx[:, :, h_dim:]
                d_h_next = d_h_next * (1.0 - z_gate) + d_r_hg * r_gate + d_hx[:, :, :h_dim]
        else:
            d_h_tcn2[:, -1] += d_h_temp

        # TCN blocks backprop
        h_dim = cfg.hidden_dim
        if cfg.use_tcn:
            d_h_tcn1 = np.zeros_like(cache["h_tcn1"])
            for t in range(t_len - 1, -1, -1):
                cat = cache["tcn2_in_list"][t]
                base = np.tanh(cat @ p["W_tcn2"] + p["b_tcn2"])
                d_pre = d_h_tcn2[:, t] * (1.0 - base ** 2)
                grads["W_tcn2"] += np.einsum("bni,bnj->ij", cat, d_pre)
                grads["b_tcn2"] += d_pre.sum(axis=(0, 1))
                d_cat = d_pre @ p["W_tcn2"].T
                d_h_tcn1[:, max(0, t - 4)] += d_cat[:, :, :h_dim]
                d_h_tcn1[:, max(0, t - 2)] += d_cat[:, :, h_dim : 2 * h_dim]
                d_h_tcn1[:, t] += d_cat[:, :, 2 * h_dim :] + 0.5 * d_h_tcn2[:, t]

            d_h_in = np.zeros_like(cache["h_in"])
            for t in range(t_len - 1, -1, -1):
                cat = cache["tcn1_in_list"][t]
                base = np.tanh(cat @ p["W_tcn1"] + p["b_tcn1"])
                d_pre = d_h_tcn1[:, t] * (1.0 - base ** 2)
                grads["W_tcn1"] += np.einsum("bni,bnj->ij", cat, d_pre)
                grads["b_tcn1"] += d_pre.sum(axis=(0, 1))
                d_cat = d_pre @ p["W_tcn1"].T
                d_h_in[:, max(0, t - 2)] += d_cat[:, :, :h_dim]
                d_h_in[:, max(0, t - 1)] += d_cat[:, :, h_dim : 2 * h_dim]
                d_h_in[:, t] += d_cat[:, :, 2 * h_dim :] + 0.5 * d_h_tcn1[:, t]
        else:
            d_h_in = d_h_tcn2

        # Input projection backprop
        d_pre_in = d_h_in * (1.0 - cache["h_in"] ** 2)
        grads["W_in"] = np.einsum("btnf,btnh->fh", cache["xm"], d_pre_in)
        grads["b_in"] = d_pre_in.sum(axis=(0, 1, 2))

        # L2 weight decay on weight matrices only
        total_loss = reg_loss + cls_loss_weight * cls_loss
        for k in grads:
            if k.startswith("W_") or k.startswith("E"):
                grads[k] += weight_decay * p[k]

        return total_loss, grads

    def adam_step(
        self,
        grads: Dict[str, np.ndarray],
        lr: float = 0.008,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        clip_norm: float = 5.0,
    ) -> None:
        # Global norm clipping
        sq_sum = sum(float(np.sum(g ** 2)) for g in grads.values())
        norm = np.sqrt(sq_sum + 1e-12)
        scale = min(1.0, clip_norm / norm)

        self.step_count += 1
        bc1 = 1.0 - beta1 ** self.step_count
        bc2 = 1.0 - beta2 ** self.step_count

        for k, g in grads.items():
            gs = g * scale
            self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * gs
            self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (gs ** 2)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def predict(
        self, x: np.ndarray, physical_adj: np.ndarray, batch_size: int = 128
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batched inference returning (flow_pred_norm, cong_probs)."""
        flows, probs = [], []
        n = x.shape[0]
        for s in range(0, n, batch_size):
            fp, cl, _ = self.forward(x[s : s + batch_size], physical_adj, return_cache=False)
            flows.append(fp)
            probs.append(_softmax(cl, axis=-1))
        return np.concatenate(flows, axis=0), np.concatenate(probs, axis=0)

    def save(self, path: str | Path, extra_meta: Optional[Dict] = None) -> None:
        import json

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {f"param__{k}": v for k, v in self.params.items()}
        meta = {"cfg": asdict(self.cfg)}
        if extra_meta:
            meta.update(extra_meta)
        payload["__meta_json__"] = np.array([json.dumps(meta)])
        np.savez_compressed(p, **payload)

    @classmethod
    def load(cls, path: str | Path) -> Tuple["AHGTNNumPy", Dict]:
        import json

        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["__meta_json__"][0]))
        cfg_dict = meta["cfg"]
        cfg_dict["context_indices"] = tuple(cfg_dict["context_indices"])
        model = cls(AHGTNConfig(**cfg_dict))
        for k in list(model.params.keys()):
            model.params[k] = data[f"param__{k}"].astype(np.float32)
        return model, meta


def train_ahgtn(
    model: AHGTNNumPy,
    splits: Dict,
    physical_adj: np.ndarray,
    epochs: int = 24,
    batch_size: int = 32,
    lr: float = 0.008,
    weight_decay: float = 0.0005,
    class_weights: Tuple[float, ...] = (1.0, 1.15, 1.65),
    verbose: bool = True,
) -> Dict:
    """Train AHGTN with cosine LR decay and early best-checkpoint restoration."""
    x_tr, y_tr_f, y_tr_c = splits["train"]["x"], splits["train"]["y_flow_norm"], splits["train"]["y_cong"]
    x_va, y_va_f, y_va_c = splits["val"]["x"], splits["val"]["y_flow_norm"], splits["val"]["y_cong"]
    cw = np.array(class_weights, dtype=np.float32)
    rng = np.random.default_rng(model.cfg.seed + 100)

    n_tr = x_tr.shape[0]
    best_val = float("inf")
    best_params = {k: v.copy() for k, v in model.params.items()}
    history = {"train_loss": [], "val_mae_norm": [], "val_acc": []}

    for ep in range(1, epochs + 1):
        perm = rng.permutation(n_tr)
        # Cosine annealing schedule
        ep_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(epochs, 1))))
        ep_losses = []
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            fp, cl, cache = model.forward(x_tr[idx], physical_adj, return_cache=True)
            loss, grads = model.backward_and_loss(
                cache, fp, cl, y_tr_f[idx], y_tr_c[idx], cw, weight_decay=weight_decay
            )
            model.adam_step(grads, lr=ep_lr)
            ep_losses.append(loss)

        va_f, va_p = model.predict(x_va, physical_adj)
        va_mae = float(np.mean(np.abs(va_f - y_va_f)))
        va_acc = float(np.mean(np.argmax(va_p, axis=-1) == y_va_c))
        tr_loss = float(np.mean(ep_losses))

        history["train_loss"].append(round(tr_loss, 5))
        history["val_mae_norm"].append(round(va_mae, 5))
        history["val_acc"].append(round(va_acc, 5))

        if va_mae < best_val:
            best_val = va_mae
            best_params = {k: v.copy() for k, v in model.params.items()}

        if verbose and (ep == 1 or ep % 5 == 0 or ep == epochs):
            print(f"  Epoch {ep:02d}/{epochs} | lr={ep_lr:.4f} | "
                  f"train_loss={tr_loss:.4f} | val_mae_norm={va_mae:.4f} | val_acc={va_acc:.3f}")

    model.params = best_params
    return history
