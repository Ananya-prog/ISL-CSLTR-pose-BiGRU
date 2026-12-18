"""
Build every paper figure and table from the logged results (nothing typed by hand).

    python make_figures.py                 # uses main_hs results if present, else main

Inputs (whatever exists is used, missing ones are skipped with a message):
    results/leaky_comparison.csv, results/leaky_stats.json
    results/kp_summary_{main,main_hs,ablation,quick,depth,heads}.csv
    results/kpmain*_f*_s*/history.csv, confusion_video.npy, test_predictions.csv
    results/benchmark_kp.json, results/live_eval_trials.csv
Outputs (results/figures/):
    fig_protocol.png, fig_ablation.png, significance_tests.csv, fig_depth_heads.png, fig_curves.png,
    fig_confusion.png, fig_per_class.png, per_class_accuracy.csv,
    paper_numbers.md   <- every number for the manuscript in one file
"""

import os
import glob
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="scipy")

import config as C

R = C.RESULTS_DIR
OUT = os.path.join(R, "figures")

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

notes = []


def md(obj, index=True):
    try:
        return obj.to_markdown(index=index)
    except ImportError:                       # tabulate not installed
        return "```\n" + obj.to_string(index=index) + "\n```"


def note(line=""):
    notes.append(line)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("saved", name)


def read(name):
    path = os.path.join(R, name)
    return pd.read_csv(path) if os.path.exists(path) else None


# ---------------------------------------------------------------------------
def fig_protocol():
    df = read("leaky_comparison.csv")
    if df is None:
        print("skip fig_protocol (run reproduce_leaky.py)")
        return
    protocols = list(dict.fromkeys(df["protocol"]))
    feats = list(dict.fromkeys(df["features"]))
    colors = {feats[0]: ORANGE, feats[-1]: BLUE} if len(feats) > 1 else {feats[0]: BLUE}
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    w = 0.36
    for j, f in enumerate(feats):
        vals = [float(df[(df.protocol == p) & (df.features == f)]["test_clip_acc"].iloc[0])
                for p in protocols]
        xs = np.arange(len(protocols)) + (j - (len(feats) - 1) / 2) * (w + 0.03)
        ax.bar(xs, vals, w, color=colors[f], label=f, edgecolor="white", linewidth=1)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.axhline(100 / 97, color=MUTED, lw=0.8, ls="--", label="Chance (1/97)")
    ax.set_xticks(range(len(protocols)))
    ax.set_xticklabels([p.replace(": ", ":\n") for p in protocols])
    ax.set_ylabel("Test clip accuracy (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    save(fig, "fig_protocol.png")

    note("## Protocol comparison (16-frame clips, fold 0)")
    note(md(df, index=False))
    st = os.path.join(R, "leaky_stats.json")
    if os.path.exists(st):
        s = json.load(open(st))
        note("")
        note(f"Old protocol: {s['rows']:,} rows, {s['unique_clips']:,} unique clips, "
             f"{s['duplicate_rows_pct']:.1f}% duplicate rows; "
             f"{s['test_rows_with_identical_clip_in_train_pct']:.1f}% of test rows have an identical "
             f"clip in train; {s['test_rows_whose_video_is_in_train_pct']:.1f}% come from a training video.")
    note("")


# ---------------------------------------------------------------------------
def fig_ablation():
    df = read("kp_summary_ablation.csv")
    if df is None:
        df = read("kp_summary_quick.csv")
    if df is None:
        print("skip fig_ablation")
        return
    n = int(df["runs"].max())
    src = "fold 0 only" if n == 1 else f"{n} folds"
    df = df.sort_values("video_acc_mean")
    fig, ax = plt.subplots(figsize=(5.2, 0.32 * len(df) + 0.8))
    std = df["video_acc_std"].fillna(0) if "video_acc_std" in df else 0
    std = np.asarray(std, dtype=float) * np.ones(len(df))
    ax.barh(df["variant"].to_numpy(), df["video_acc_mean"].to_numpy(dtype=float), xerr=std, color=BLUE, height=0.6,
            error_kw=dict(ecolor=MUTED, lw=0.8, capsize=2))
    for y, (v, s) in enumerate(zip(df["video_acc_mean"], np.atleast_1d(std) * np.ones(len(df)))):
        ax.text(v + s + 0.8, y, f"{v:.1f}", va="center", fontsize=8, color=TEXT)
    ax.set_xlabel(f"Test video accuracy (%), mean ± std ({src})")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_ablation.png")
    note(f"## Ablation ({src}, test videos)")
    note(md(df.round(2), index=False))
    note("")


# ---------------------------------------------------------------------------
REF = "full_hs"     # set from --final


def stats_tests():
    """Paired tests across folds: final model vs every other variant."""
    runs = read("kp_runs_ablation.csv")
    if runs is None:
        print("skip stats (run ablation)")
        return
    try:
        from scipy.stats import ttest_rel, wilcoxon
    except ImportError:
        print("skip stats (pip install scipy)")
        return
    piv = runs.pivot_table(index="fold", columns="variant", values="video_acc")
    if REF not in piv:
        return
    rows = []
    for v in piv.columns:
        if v == REF:
            continue
        pair = piv[[REF, v]].dropna()
        if len(pair) < 3:
            continue
        diff = pair[REF] - pair[v]
        t_p = ttest_rel(pair[REF], pair[v]).pvalue
        try:
            w_p = wilcoxon(pair[REF], pair[v]).pvalue
        except ValueError:
            w_p = float("nan")
        rows.append({"variant": v, "folds": len(pair), "final_minus_variant_mean": diff.mean(),
                     "diff_std": diff.std(), "folds_final_better": int((diff > 0).sum()),
                     "paired_t_p": t_p, "wilcoxon_p": w_p})
    if not rows:
        print("skip stats (need at least 3 folds per variant)")
        return
    df = pd.DataFrame(rows)
    # Holm-Bonferroni correction over all comparisons with the final model
    order = np.argsort(df["paired_t_p"].to_numpy())
    m, running, adj = len(df), 0.0, np.empty(len(df))
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * df["paired_t_p"].iloc[i]))
        adj[i] = running
    df["paired_t_p_holm"] = adj
    df = df.sort_values("final_minus_variant_mean", ascending=False).round(4)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "significance_tests.csv"), index=False)
    note(f"## Significance: final model ({REF}) vs each variant, paired over folds")
    note("Wilcoxon with 5 folds cannot go below p = 0.0625 (two-sided); report the paired t-test "
         "as the main test and the Wilcoxon / 'folds better' count as support. "
         "paired_t_p_holm = Holm-Bonferroni adjusted over all comparisons in this table.")
    note(md(df, index=False))
    note("")


# ---------------------------------------------------------------------------
def fig_depth_heads():
    d, h = read("kp_summary_depth.csv"), read("kp_summary_heads.csv")
    if d is None and h is None:
        print("skip fig_depth_heads")
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    for ax, df, key, label in [(axes[0], d, "L", "Transformer layers"),
                               (axes[1], h, "H", "Attention heads")]:
        if df is None:
            ax.set_visible(False)
            continue
        df = df.copy()
        df["x"] = df["variant"].str.extract(rf"{key}(\d+)").astype(int)
        df = df.sort_values("x")
        ax.errorbar(df["x"].to_numpy(), df["video_acc_mean"].to_numpy(dtype=float),
                    yerr=df["video_acc_std"].fillna(0).to_numpy(dtype=float),
                    color=BLUE, lw=2, marker="o", ms=5, capsize=3, ecolor=MUTED)
        ax.set_xscale("log", base=2)
        ax.set_xticks(df["x"].to_numpy())
        ax.set_xticklabels(df["x"].to_numpy())
        ax.set_xlabel(label)
        note(f"## {label} (test videos, 5 folds)")
        note(md(df[["x", "runs", "trainable_params", "video_acc_mean", "video_acc_std",
                    "macro_f1_mean"]].round(2), index=False))
        note("")
    axes[0].set_ylabel("Test video accuracy (%)")
    save(fig, "fig_depth_heads.png")


# ---------------------------------------------------------------------------
def fig_curves(prefix):
    path = os.path.join(R, f"{prefix}f0_s42", "history.csv")
    if not os.path.exists(path):
        print("skip fig_curves")
        return
    h = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    ep = h["epoch"].to_numpy()
    for ax, col, lab in [(axes[0], "acc", "Accuracy (%)"), (axes[1], "loss", "Loss")]:
        k = 100 if col == "acc" else 1
        for name, colr in [("train", BLUE), ("val", ORANGE)]:
            y = k * h[f"{name}_{col}"].to_numpy(dtype=float)
            ax.plot(ep, y, color=colr, lw=2)
            ax.text(ep[-1] + 0.5, y[-1], name, color=colr, va="center", fontsize=8)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(lab)
        ax.set_xlim(right=ep[-1] * 1.12 + 1)
    save(fig, "fig_curves.png")


# ---------------------------------------------------------------------------
def per_class(prefix):
    runs = sorted(glob.glob(os.path.join(R, f"{prefix}f*_s42")))
    runs = [r for r in runs if os.path.exists(os.path.join(r, "test_predictions.csv"))]
    if not runs:
        print("skip fig_confusion / fig_per_class")
        return
    cm = sum(np.load(os.path.join(r, "confusion_video.npy")) for r in runs)
    preds = pd.concat([pd.read_csv(os.path.join(r, "test_predictions.csv")) for r in runs])

    names = (pd.read_csv(C.CLIPS_CSV).drop_duplicates("label").set_index("label")["sentence"])
    norm = cm / np.clip(cm.sum(1, keepdims=True), 1, None)

    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xlabel("Predicted sentence (class index)")
    ax.set_ylabel("True sentence (class index)")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Share of test videos")
    save(fig, "fig_confusion.png")

    pc = (preds.assign(ok=(preds["pred"] == preds["label"]).astype(int))
          .groupby("label").agg(test_videos=("ok", "size"), correct=("ok", "sum")).reset_index())
    pc["accuracy_pct"] = 100 * pc["correct"] / pc["test_videos"]
    pc["sentence"] = pc["label"].map(names)
    pc = pc.sort_values("accuracy_pct", ascending=False)
    os.makedirs(OUT, exist_ok=True)
    pc.to_csv(os.path.join(OUT, "per_class_accuracy.csv"), index=False)

    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    bins = np.linspace(0, 100, 11)
    ax.hist(pc["accuracy_pct"].to_numpy(dtype=float), bins=bins, color=BLUE, edgecolor="white", linewidth=1.5)
    ax.set_xlabel("Per-sentence test accuracy over all folds (%)")
    ax.set_ylabel("Number of sentences")
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.grid(axis="x", visible=False)
    save(fig, "fig_per_class.png")

    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = []
    for flat in np.argsort(off, axis=None)[::-1][:15]:
        i, j = np.unravel_index(flat, off.shape)
        if off[i, j] == 0:
            break
        pairs.append({"true": names.get(i, i), "predicted_as": names.get(j, j),
                      "times": int(off[i, j]), "true_test_videos": int(cm[i].sum())})
    note("## Most frequent confusions (all folds, seed 42)")
    note(md(pd.DataFrame(pairs), index=False))
    note("")

    note(f"## Per-sentence accuracy (all {len(runs)} folds, seed 42, test videos)")
    note(f"Sentences never recognised: {(pc.accuracy_pct == 0).sum()} of {len(pc)}; "
         f"recognised in every test video: {(pc.accuracy_pct == 100).sum()}")
    note("Best 10:")
    note(md(pc.head(10)[["sentence", "test_videos", "correct", "accuracy_pct"]].round(1), index=False))
    note("Worst 10:")
    note(md(pc.tail(10)[["sentence", "test_videos", "correct", "accuracy_pct"]].round(1), index=False))
    note("")


# ---------------------------------------------------------------------------
def summaries(main_group):
    df = read(f"kp_summary_{main_group}.csv")
    if df is not None:
        note(f"## Main result ({main_group}, test videos, mean ± std over folds x seeds)")
        note(md(df.round(2), index=False))
        runs = read(f"kp_runs_{main_group}.csv")
        if runs is not None:
            per_fold = runs.groupby("fold")["video_acc"].agg(["mean", "std", "count"]).round(2)
            note("\nPer fold:")
            note(md(per_fold))
        note("")
    b = os.path.join(R, "benchmark_kp.json")
    if os.path.exists(b):
        note("## Benchmark (keypoint model)")
        note("```json\n" + open(b).read() + "\n```")
        note("")
    t = read("live_eval_trials.csv")
    if t is not None:
        note("## Live test")
        note(f"Signers {t.signer.nunique()}, sentences {t.target.nunique()}, trials {len(t)}, "
             f"accuracy {100 * t.correct.mean():.1f}%")
        note(md((100 * t.groupby("signer")["correct"].mean()).round(1)))
        note("")
    sp = pd.read_csv(C.SPLITS_CSV)
    note("## Dataset")
    note(f"Classes {sp.label.nunique()}, videos {sp.video_id.nunique()}, clips {len(sp):,}, "
         f"videos per class mean {sp.drop_duplicates('video_id').groupby('label').size().mean():.2f}")
    for f in range(C.NUM_FOLDS):
        v = sp.drop_duplicates("video_id")[f"split_f{f}"].value_counts()
        note(f"Fold {f}: train/val/test videos = {v.get('train', 0)}/{v.get('val', 0)}/{v.get('test', 0)}")
    note("")


def main(group, final=None):
    global REF
    if final:
        REF, group, prefix = final, "final", f"kpfinal_{final}_"
    else:
        prefix = "kpmainhs_" if group == "main_hs" else "kpmain_"
    summaries(group)
    fig_protocol()
    fig_ablation()
    stats_tests()
    fig_depth_heads()
    fig_curves(prefix)
    per_class(prefix)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "paper_numbers.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(notes))
    print("saved paper_numbers.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--group", default=None, help="main or main_hs")
    p.add_argument("--final", default=None, help="final variant chosen on validation, e.g. bigru")
    a = p.parse_args()
    g = a.group or ("main_hs" if os.path.exists(os.path.join(R, "kp_summary_main_hs.csv")) else "main")
    main(g, a.final)
