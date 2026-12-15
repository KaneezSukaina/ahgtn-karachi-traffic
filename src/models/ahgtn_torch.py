"""PyTorch GPU companion implementation of AHGTN (for Google Colab / Kaggle).

Mirrors `src/models/ahgtn_numpy.py` so trained pipelines scale cleanly to full-resolution
authorized Karachi CCTV datasets when CUDA GPUs are available.
"""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - optional GPU dependency
    torch = None
    nn = object
    F = None


class AHGTNTorch(nn.Module if torch is not None else object):
    """Adaptive Heterogeneous Graph-Temporal Network in PyTorch."""

    def __init__(
        self,
        num_nodes: int = 6,
        num_features: int = 14,
        hidden_dim: int = 32,
        adaptive_dim: int = 10,
        num_horizons: int = 3,
        num_classes: int = 3,
        context_indices=(9, 10, 11, 12, 13),
        dropout: float = 0.15,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is not installed. Use AHGTNNumPy on CPU.")
        super().__init__()
        self.num_nodes = num_nodes
        self.num_horizons = num_horizons
        self.num_classes = num_classes
        self.context_indices = list(context_indices)

        self.in_proj = nn.Linear(num_features, hidden_dim)
        self.tcn1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=2, dilation=1)
        self.tcn2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=4, dilation=2)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)

        self.phys_lin = nn.Linear(hidden_dim, hidden_dim)
        self.adp_lin = nn.Linear(hidden_dim, hidden_dim)
        self.node_e1 = nn.Parameter(torch.randn(num_nodes, adaptive_dim) * 0.25)
        self.node_e2 = nn.Parameter(torch.randn(num_nodes, adaptive_dim) * 0.25)

        self.ctx_lin = nn.Linear(len(self.context_indices), hidden_dim)
        self.gate = nn.Linear(4 * hidden_dim, 4)
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        self.reg_head = nn.Linear(hidden_dim, num_horizons)
        self.cls_head = nn.Linear(hidden_dim, num_horizons * num_classes)

    def adaptive_adj(self):
        return F.softmax(F.relu(self.node_e1 @ self.node_e2.T), dim=-1)

    def forward(self, x, physical_adj):
        # x: (B, T, N, F)
        b, t, n, _ = x.shape
        h = torch.tanh(self.in_proj(x))
        # Reshape to (B*N, H, T) for causal dilated TCN
        ht = h.permute(0, 2, 3, 1).reshape(b * n, -1, t)
        c1 = torch.tanh(self.tcn1(ht)[..., :t]) + 0.5 * ht
        c2 = torch.tanh(self.tcn2(c1)[..., :t]) + 0.5 * c1
        seq = c2.permute(0, 2, 1)  # (B*N, T, H)
        _, h_last = self.gru(seq)
        h_temp = h_last.squeeze(0).reshape(b, n, -1)

        h_phys = torch.tanh(self.phys_lin(torch.einsum("ij,bjh->bih", physical_adj, h_temp)))
        a_adp = self.adaptive_adj()
        h_adp = torch.tanh(self.adp_lin(torch.einsum("ij,bjh->bih", a_adp, h_temp)))
        ctx = x[:, -1, :, self.context_indices]
        h_ctx = torch.tanh(self.ctx_lin(ctx))

        streams = torch.stack([h_temp, h_phys, h_adp, h_ctx], dim=2)
        gw = F.softmax(self.gate(torch.cat([h_temp, h_phys, h_adp, h_ctx], dim=-1)), dim=-1)
        fused = torch.einsum("bnk,bnkh->bnh", gw, streams)
        out = self.readout(fused) + 0.35 * h_temp

        flow_pred = self.reg_head(out).permute(0, 2, 1)
        cong_logits = (
            self.cls_head(out)
            .reshape(b, n, self.num_horizons, self.num_classes)
            .permute(0, 2, 1, 3)
        )
        return flow_pred, cong_logits, a_adp
