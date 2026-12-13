"""Generate publication-quality IEEE figures directly from `outputs/results.json`."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

TEAL = "#0f766e"
CYAN = "#0284c7"
AMBER = "#d97706"
CORAL = "#dc2626"
PURPLE = "#6d28d9"
SLATE = "#475569"


def fig_architecture(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.35))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    boxes = [
        (0.15, 1.05, 1.25, 1.1, "CCTV Video\n(Authorized)", "#e0f2fe", CYAN),
        (1.68, 1.05, 1.38, 1.1, "YOLO + ByteTrack\n& Privacy Blur", "#ccfbf1", TEAL),
        (3.34, 1.05, 1.32, 1.1, "5-min Traffic\nFeatures (14-D)", "#fef3c7", AMBER),
        (4.94, 1.95, 1.35, 0.85, "Physical Graph\n(Road Topology)", "#ede9fe", PURPLE),
        (4.94, 0.92, 1.35, 0.85, "Adaptive Graph\nsoftmax(ReLU(E1E2ᵀ))", "#f3e8ff", PURPLE),
        (4.94, 0.12, 1.35, 0.62, "Context Stream\n(ToD, Rain, Inc.)", "#e2e8f0", SLATE),
        (6.60, 1.05, 1.25, 1.1, "TCN + GRU &\nGated Fusion", "#ccfbf1", TEAL),
        (8.15, 1.62, 1.65, 0.95, "5/10/15-min Flow\n& Congestion Heads", "#fee2e2", CORAL),
        (8.15, 0.45, 1.65, 0.92, "SHAP Attribution\n& Text Summary", "#fef3c7", AMBER),
    ]

    for x, y, w, h, txt, fc, ec in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.1",
            facecolor=fc, edgecolor=ec, linewidth=1.2
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.9, color="#0f172a", fontweight="bold")

    arrows = [
        ((1.42, 1.60), (1.66, 1.60)),
        ((3.08, 1.60), (3.32, 1.60)),
        ((4.68, 1.85), (4.92, 2.36)),
        ((4.68, 1.60), (4.92, 1.35)),
        ((4.68, 1.30), (4.92, 0.43)),
        ((6.31, 2.36), (6.58, 1.82)),
        ((6.31, 1.35), (6.58, 1.56)),
        ((6.31, 0.43), (6.58, 1.28)),
        ((7.87, 1.78), (8.13, 2.08)),
        ((7.87, 1.35), (8.13, 0.95)),
    ]
    for p1, p2 in arrows:
        ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.05))

    ax.set_title("End-to-End AHGTN Framework for Heterogeneous Urban Traffic Forecasting", pad=4, fontsize=9.2)
    fig.tight_layout(pad=0.4)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_adjacencies(res: dict, out_path: Path) -> None:
    phys = np.array(res["graphs"]["physical_adj"])
    adp = np.array(res["graphs"]["adaptive_adj"])
    labels = [c["id"].replace("CAM-0", "C") for c in res["meta"]["cameras"]]

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.75))
    for ax, mat, title, cmap in [
        (axes[0], phys, "Physical Road Topology ($A_{\\mathrm{phys}}$)", "Teal_r" if "Teal_r" in plt.colormaps() else "YlGnBu"),
        (axes[1], adp, "Learned Adaptive Graph ($A_{\\mathrm{adp}}$)", "Purples"),
    ]:
        im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=max(0.45, float(mat.max())))
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
        ax.set_title(title, pad=6)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if val > 0.28 else "#1e293b")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout(pad=1.0)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_horizon_comparison(res: dict, out_path: Path) -> None:
    models = list(res["models"].keys())
    short = ["Hist. Avg", "Ridge ML", "TCN-GRU", "Fixed GNN", "AHGTN"]
    colors = [SLATE, "#64748b", CYAN, PURPLE, TEAL]
    horizons = ["5m", "10m", "15m"]
    x = np.arange(len(horizons))
    w = 0.16

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for i, m in enumerate(models):
        maes = [res["models"][m]["per_horizon"][h]["regression"]["mae"] for h in horizons]
        f1s = [res["models"][m]["per_horizon"][h]["classification"]["macro_f1"] for h in horizons]
        axes[0].bar(x + (i - 2) * w, maes, width=w, color=colors[i], label=short[i])
        axes[1].bar(x + (i - 2) * w, f1s, width=w, color=colors[i], label=short[i])

    axes[0].set_xticks(x); axes[0].set_xticklabels(["+5 min", "+10 min", "+15 min"])
    axes[0].set_ylabel("MAE (veh / 5 min)")
    axes[0].set_title("(a) Flow Error by Horizon (Lower Better)")
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    axes[1].set_xticks(x); axes[1].set_xticklabels(["+5 min", "+10 min", "+15 min"])
    axes[1].set_ylabel("Macro-F1 Score")
    axes[1].set_ylim(0.45, 1.0)
    axes[1].set_title("(b) Congestion Macro-F1 (Higher Better)")
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_ablation(res: dict, out_path: Path) -> None:
    full_mae = res["models"]["AHGTN (Proposed)"]["overall"]["regression"]["mae"]
    full_f1 = res["models"]["AHGTN (Proposed)"]["overall"]["classification"]["macro_f1"]
    names = ["AHGTN (Full)"] + list(res["ablations"].keys())
    maes = [full_mae] + [v["overall"]["regression"]["mae"] for v in res["ablations"].values()]
    f1s = [full_f1] + [v["overall"]["classification"]["macro_f1"] for v in res["ablations"].values()]

    y = np.arange(len(names))[::-1]
    cols = [TEAL] + [AMBER] * (len(names) - 1)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)
    axes[0].barh(y, maes, color=cols, height=0.62)
    axes[0].set_yticks(y); axes[0].set_yticklabels(names)
    axes[0].set_xlabel("Overall MAE (veh / 5 min)")
    axes[0].set_title("(a) Ablation Impact on Flow MAE")
    axes[0].grid(axis="x", linestyle=":", alpha=0.5)
    for yi, v in zip(y, maes):
        axes[0].text(v + 0.12, yi, f"{v:.2f}", va="center", fontsize=6.8)

    axes[1].barh(y, f1s, color=cols, height=0.62)
    axes[1].set_xlabel("Overall Macro-F1")
    axes[1].set_xlim(min(f1s) - 0.05, min(1.0, max(f1s) + 0.05))
    axes[1].set_title("(b) Ablation Impact on Macro-F1")
    axes[1].grid(axis="x", linestyle=":", alpha=0.5)
    for yi, v in zip(y, f1s):
        axes[1].text(v + 0.003, yi, f"{v:.3f}", va="center", fontsize=6.8)

    fig.tight_layout(pad=0.9)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_timeline(tl: dict, out_path: Path) -> None:
    n = len(tl["true_flow_5m"])
    hours = np.arange(n) * 5.0 / 60.0
    fig, ax = plt.subplots(figsize=(7.0, 2.5))

    inc = np.array(tl["incident_flag"])
    if np.any(inc > 0.2):
        ax.fill_between(hours, 0, max(tl["true_flow_5m"]) * 1.12, where=inc > 0.2,
                        color=CORAL, alpha=0.14, label="Incident Window")

    ax.plot(hours, tl["ha_flow_5m"], color="#64748b", ls="--", lw=1.1, label="Hist. Avg (+5m)")
    ax.plot(hours, tl["pred_flow_15m"], color=CYAN, lw=1.25, alpha=0.9, label="AHGTN (+15m)")
    ax.plot(hours, tl["pred_flow_5m"], color=TEAL, lw=1.45, label="AHGTN (+5m)")
    ax.plot(hours, tl["true_flow_5m"], color="#0f172a", lw=1.1, alpha=0.85, label="Observed Flow")

    ax.set_xlabel("Elapsed Replay Time (hours)")
    ax.set_ylabel("Flow (veh / 5 min)")
    ax.set_title(f"24-Hour Test Replay at {tl['camera_id']} ({tl['camera_name']})")
    ax.set_ylim(0, max(tl["true_flow_5m"]) * 1.12)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=7.0)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_xai(res: dict, out_path: Path) -> None:
    ranked = res["explainability"]["global"]["ranked_features"][:8]
    labels = [r["label"] for r in ranked][::-1]
    shares = [r["share_pct"] for r in ranked][::-1]
    fc = res["explainability"]["faithfulness"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55))
    axes[0].barh(labels, shares, color=TEAL, height=0.64)
    axes[0].set_xlabel("Share of Attribution (%)")
    axes[0].set_title("(a) Top Permutation Feature Importances")
    axes[0].grid(axis="x", linestyle=":", alpha=0.5)

    axes[1].plot(fc["k_removed"], fc["top_k_mae_norm"], "o-", color=CORAL, lw=1.8, label="Top-$k$ Removed")
    axes[1].plot(fc["k_removed"], fc["random_k_mae_norm"], "s--", color=CYAN, lw=1.6, label="Random-$k$ Removed")
    axes[1].set_xlabel("Number of Features Masked ($k$)")
    axes[1].set_ylabel("Normalized MAE")
    axes[1].set_title("(b) Explanation Faithfulness Check")
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend(frameon=False)

    fig.tight_layout(pad=0.9)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_robustness_and_cm(res: dict, out_path: Path) -> None:
    dr = res["dropout_robustness"]
    rates = dr["rates_pct"]
    cm = np.array(res["models"]["AHGTN (Proposed)"]["overall"]["classification"]["confusion_matrix"], dtype=np.float64)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    cls_lbls = ["Free Flow", "Moderate", "Severe"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55))

    styles = [
        ("Ridge ML", "#64748b", "^--"),
        ("TCN-GRU", CYAN, "s:"),
        ("Fixed-Graph GNN", PURPLE, "d-."),
        ("AHGTN", TEAL, "o-"),
    ]
    for name, col, fmt in styles:
        axes[0].plot(rates, dr["models"][name], fmt, color=col, lw=1.8, markersize=4.5, label=name)
    axes[0].set_xticks(rates)
    axes[0].set_xticklabels([f"{r}%" for r in rates])
    axes[0].set_xlabel("Dropped / Missing CCTV Feature Rate")
    axes[0].set_ylabel("Flow MAE (veh / 5 min)")
    axes[0].set_title("(a) Missing-Frame Dropout Robustness")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend(frameon=False, fontsize=7.0)

    im = axes[1].imshow(cm_norm, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    axes[1].set_xticks(range(3)); axes[1].set_xticklabels(cls_lbls)
    axes[1].set_yticks(range(3)); axes[1].set_yticklabels(cls_lbls)
    axes[1].set_xlabel("Predicted State")
    axes[1].set_ylabel("True State")
    axes[1].set_title("(b) AHGTN Normalized Confusion Matrix")
    for i in range(3):
        for j in range(3):
            axes[1].text(
                j, i, f"{cm_norm[i, j]*100:.1f}%\n({int(cm[i, j])})",
                ha="center", va="center", fontsize=6.7,
                color="white" if cm_norm[i, j] > 0.55 else "#0f172a",
            )
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    fig.tight_layout(pad=0.9)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    res = json.loads((root / "outputs" / "results.json").read_text(encoding="utf-8"))
    tl = json.loads((root / "outputs" / "sample_timeline.json").read_text(encoding="utf-8"))

    for target_dir in (root / "outputs" / "figures", root / "paper" / "figures"):
        target_dir.mkdir(parents=True, exist_ok=True)
        fig_architecture(target_dir / "fig1_architecture.pdf")
        fig_adjacencies(res, target_dir / "fig2_adjacencies.pdf")
        fig_horizon_comparison(res, target_dir / "fig3_horizon_comparison.pdf")
        fig_ablation(res, target_dir / "fig4_ablation.pdf")
        fig_timeline(tl, target_dir / "fig5_timeline.pdf")
        fig_xai(res, target_dir / "fig6_xai.pdf")
        if "dropout_robustness" in res:
            fig_robustness_and_cm(res, target_dir / "fig7_robustness_cm.pdf")

    # Also save PNG preview copies in outputs/figures
    out_png = root / "outputs" / "figures"
    fig_architecture(out_png / "fig1_architecture.png")
    fig_horizon_comparison(res, out_png / "fig3_horizon_comparison.png")
    fig_ablation(res, out_png / "fig4_ablation.png")
    fig_timeline(tl, out_png / "fig5_timeline.png")
    fig_xai(res, out_png / "fig6_xai.png")
    if "dropout_robustness" in res:
        fig_robustness_and_cm(res, out_png / "fig7_robustness_cm.png")
    print("Generated all 7 publication figures in paper/figures/ and outputs/figures/.")


if __name__ == "__main__":
    main()
