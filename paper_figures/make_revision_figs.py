"""Paper figures 3, 5, 6 and 7 (numbers copied from the logged result tables).
Run from inside paper_figures/:  python make_revision_figs.py"""
import sys
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, LBLUE, ORANGE, LORANGE = "#257de0", "#8fb8ec", "#f47230", "#f8b48f"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 300, "font.size": 8,
                     "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
CHANCE = 100 / 97

# ------------------------------------------------------------- Fig. 3 protocol (clip + video bars)
def fig_protocol():
    groups = ["Clip-level random split\n(with duplicates)", "Video-disjoint split\n(split 0)"]
    series = [("RGB, clip", LORANGE, [99.79, 0.10]), ("RGB, video", ORANGE, [99.64, 0.00]),
              ("Keypoints, clip", LBLUE, [99.55, 22.23]), ("Keypoints, video", BLUE, [99.46, 29.17])]
    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    w, x = 0.19, np.arange(2)
    for k, (lab, c, v) in enumerate(series):
        xs = x + (k - 1.5) * w
        ax.bar(xs, v, w * 0.92, color=c, label=lab, zorder=2)
        for xx, vv in zip(xs, v):
            ax.text(xx, vv + 1.5, f"{vv:.1f}", ha="center", va="bottom", fontsize=5.6, color=TEXT)
    ax.axhline(CHANCE, ls="--", lw=0.8, color=MUTED, zorder=3, label="Chance (1/97)")
    ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=7)
    ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(0, 112)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.legend(fontsize=6, frameon=False, loc="upper right", ncol=1)
    fig.tight_layout(pad=0.3); fig.savefig("fig_protocol.png", bbox_inches="tight", pad_inches=0.03); plt.close(fig)

# ------------------------------------------------------------- Fig. 5 models + ablation
def fig_models(tf_best_label):
    enc = [("BiGRU (proposed)", 44.79, 4.17, True),
           ("TCN", 43.96, 0.87, False),
           (tf_best_label, 41.88, 7.45, False),
           ("Transformer, default", 36.88, 4.64, False),
           ("LSTM + mean pool + linear", 29.38, 7.12, False),
           ("ST-GCN", 25.62, 5.29, False),
           ("RGB (EfficientViT-B0) + BiGRU", 4.38, 1.36, False),
           ("RGB (EfficientViT-B0) + Transf.", 2.92, 1.36, False)]
    abl = [("Full BiGRU model", 44.79, 4.17, True), ("− augmentation", 43.54, 2.89, False),
           ("− velocity", 42.29, 2.40, False), ("− hand shape", 41.46, 4.13, False),
           ("residual head → linear", 40.83, 4.32, False), ("attention → mean pooling", 37.08, 3.73, False)]
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.75), gridspec_kw={"height_ratios": [8, 6]})
    for ax, rows, title in zip(axes, (enc, abl), ("(a) Inputs and temporal encoders", "(b) BiGRU component ablation")):
        y = np.arange(len(rows))[::-1]
        for yy, (lab, m, s, hi) in zip(y, rows):
            ax.barh(yy, m, 0.62, color=BLUE if hi else LBLUE, zorder=2)
            ax.errorbar(m, yy, xerr=s, color=MUTED, lw=0.8, capsize=2, zorder=3)
            ax.text(m + s + 0.8, yy, f"{m:.1f}", va="center", fontsize=6.2, color=TEXT)
        ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=6.4)
        ax.axvline(CHANCE, ls="--", lw=0.7, color=MUTED, zorder=1)
        ax.set_xlim(0, 56); ax.xaxis.grid(True, color=GRID, zorder=0)
        ax.set_title(title, fontsize=7.4, loc="left", color=TEXT)
    axes[1].set_xlabel("Test accuracy (%), mean ± std, 5 splits, seed 42", fontsize=6.2)
    fig.tight_layout(pad=0.3, h_pad=0.8); fig.savefig("fig_models.png", bbox_inches="tight", pad_inches=0.03); plt.close(fig)

# ------------------------------------------------------------- Fig. 6 depth / heads with references
def fig_depth_heads(val=None):
    layers = ([1, 2, 4, 6], [36.46, 36.88, 35.21, 31.46], [2.85, 4.64, 4.91, 4.62])
    heads = ([2, 4, 8, 16], [34.38, 36.88, 37.29, 39.38], [2.33, 4.64, 2.26, 3.24])
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.85), sharey=True)
    for k, (ax, (xs, m, s), lab) in enumerate(zip(axes, (layers, heads),
                                                 ("Transformer layers (4 heads)", "Attention heads (2 layers)"))):
        pos = np.arange(len(xs))
        ax.errorbar(pos, m, yerr=s, color=BLUE, marker="o", ms=3, lw=1.2, capsize=2, label="Transformer, test")
        if val is not None:
            ax.plot(pos, val[k], color=BLUE, ls=":", marker="s", ms=2.5, lw=1, label="Transformer, validation")
        ax.axhline(44.79, color=ORANGE, lw=0.9, label="BiGRU, test (44.8)")
        ax.axhline(43.96, color="#00a884", lw=0.9, ls="--", label="TCN, test (44.0)")
        ax.set_xticks(pos); ax.set_xticklabels(xs); ax.set_xlabel(lab, fontsize=6.8)
        ax.yaxis.grid(True, color=GRID, zorder=0)
    axes[0].set_ylabel("Accuracy (%)", fontsize=7)
    axes[0].set_ylim(25, 50)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=5.6, frameon=False, bbox_to_anchor=(0.55, 1.02))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.84)); fig.savefig("fig_depth_heads.png", bbox_inches="tight", pad_inches=0.03); plt.close(fig)

# ------------------------------------------------------------- Fig. 7 per-sentence accuracy
def fig_per_class(csv):
    d = pd.read_csv(csv)
    vals = [0, 20, 40, 60, 80, 100]
    counts = [int((d.accuracy_pct.round() == v).sum()) for v in vals]
    fig, ax = plt.subplots(figsize=(3.45, 1.85))
    cols = [ORANGE if v == 0 else (BLUE if v < 100 else "#00a884") for v in vals]
    ax.bar(np.arange(6), counts, 0.7, color=cols, zorder=2)
    for i, c in enumerate(counts):
        ax.text(i, c + 0.5, str(c), ha="center", fontsize=6.5, color=TEXT)
    ax.set_xticks(np.arange(6)); ax.set_xticklabels([f"{v}%" for v in vals])
    ax.set_xlabel("Per-sentence test accuracy (five predictions each)", fontsize=6.6)
    ax.set_ylabel("Number of sentences", fontsize=7)
    ax.set_ylim(0, max(counts) + 6); ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.text(5.45, max(counts) + 2.6, f"96 sentences; {sum(counts[1:])} above 0%; median {d.accuracy_pct.median():.0f}%",
            ha="right", fontsize=6, color=MUTED)
    fig.tight_layout(pad=0.3); fig.savefig("fig_per_class.png", bbox_inches="tight", pad_inches=0.03); plt.close(fig)


if __name__ == "__main__":
    fig_protocol()
    fig_models("Transformer, best on val.")
    fig_depth_heads(val=([39.38, 41.04, 42.71, 38.54], [41.04, 41.04, 39.58, 40.83]))
    fig_per_class("../results/per_sentence_summary.csv")
