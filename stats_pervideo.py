"""
Per-video statistical comparison of the final BiGRU with every other model
(Reviewer M4). Replaces the fold-level paired t-test / Wilcoxon.

    python stats_pervideo.py

For each comparison, the test predictions of both models (seed 42) are paired
video by video over all folds:
  * exact McNemar test on the discordant pairs (two-sided)
  * paired bootstrap (10,000 resamples of the paired predictions) -> 95% CI of
    the accuracy difference
  * corrected resampled t-test over folds (Nadeau & Bengio, 2003), which
    accounts for the overlap of training sets between folds
Holm-Bonferroni correction is applied separately within each family:
  A  inputs and temporal encoders (video-disjoint protocol)
  B  BiGRU component ablations     (video-disjoint protocol)
  C  inputs and encoders under leave-one-folder-out (LOFO)
Writes results/stats_pervideo.csv and prints a table.
"""

import os
import glob

import numpy as np
import pandas as pd
from scipy.stats import binom, t as tdist

import config as C

R = C.RESULTS_DIR
N_BOOT = 10000

FAMILIES = {
    "A_encoders": ("kpabl2_bigru", 5, 96 / 404, [
        ("TCN", "kpabl2_tcn"),
        ("ST-GCN", "kprev_stgcn"),
        ("Transformer (default)", "kpabl2_full_hs"),
        ("Transformer (best on validation: linear head)", "kpabl2_linear_head"),
        ("LSTM + mean pooling + linear head", "kpabl2_lstm_meanpool_linear"),
        ("RGB EfficientViT-B0 + BiGRU", "kprev_rgb_bigru"),
        ("RGB EfficientViT-B0 + Transformer", "kpabl2_rgb_efficientvit"),
    ]),
    "B_bigru_ablation": ("kpabl2_bigru", 5, 96 / 404, [
        ("- augmentation", "kpabl2_bigru_no_aug"),
        ("- velocity", "kpabl2_bigru_no_velocity"),
        ("- hand shape", "kpabl2_bigru_minus_handshape"),
        ("- face landmarks (pose 0-10)", "kprev_bigru_noface"),
        ("residual head -> linear", "kpabl2_bigru_linear_head"),
        ("attention -> mean pooling", "kpabl2_bigru_mean_pooling"),
    ]),
    "C_lofo": ("lofo_bigru", 7, None, [
        ("TCN", "lofo_tcn"),
        ("ST-GCN", "lofo_stgcn"),
        ("Transformer (default)", "lofo_transformer"),
        ("RGB EfficientViT-B0 + BiGRU", "lofo_rgb_bigru"),
    ]),
}


def load(prefix, k):
    frames = []
    for f in range(k):
        path = os.path.join(R, f"{prefix}_f{f}", "test_predictions.csv")
        if not os.path.exists(path):
            return None
        d = pd.read_csv(path)
        d["fold"] = f
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def main():

    rng = np.random.default_rng(0)
    rows = []

    for fam, (ref_prefix, k, ratio, comps) in FAMILIES.items():
        ref = load(ref_prefix, k)
        if ref is None:
            print(f"[{fam}] reference {ref_prefix} missing, skipped")
            continue
        fam_rows = []
        for name, prefix in comps:
            other = load(prefix, k)
            if other is None:
                print(f"[{fam}] {prefix} missing, skipped")
                continue
            m = ref.merge(other, on=["fold", "video_id", "label"], suffixes=("_ref", "_oth"))
            a = (m["pred_ref"] == m["label"]).to_numpy()
            b = (m["pred_oth"] == m["label"]).to_numpy()
            n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
            p_mcn = min(1.0, 2 * binom.cdf(min(n01, n10), n01 + n10, 0.5)) if n01 + n10 else 1.0
            diff = a.mean() - b.mean()
            idx = rng.integers(0, len(a), size=(N_BOOT, len(a)))
            boot = a[idx].mean(1) - b[idx].mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            fold_d = m.assign(d=a.astype(float) - b.astype(float)).groupby("fold")["d"].mean().to_numpy()
            if ratio is not None and len(fold_d) > 1 and fold_d.std(ddof=1) > 0:
                tstat = fold_d.mean() / np.sqrt((1 / len(fold_d) + ratio) * fold_d.var(ddof=1))
                p_cv = 2 * tdist.sf(abs(tstat), len(fold_d) - 1)
            else:
                p_cv = np.nan
            fam_rows.append({"family": fam, "compared_with_final": name, "paired_predictions": len(a),
                             "acc_final_pct": 100 * a.mean(), "acc_other_pct": 100 * b.mean(),
                             "difference_points": 100 * diff, "ci95_low": 100 * lo, "ci95_high": 100 * hi,
                             "only_final_correct": n10, "only_other_correct": n01,
                             "mcnemar_p": p_mcn, "corrected_t_p": p_cv,
                             "folds_final_better": int((fold_d > 0).sum()), "folds": len(fold_d)})
        if fam_rows:
            adj = holm([r["mcnemar_p"] for r in fam_rows])
            for r, a_ in zip(fam_rows, adj):
                r["mcnemar_p_holm"] = a_
            rows += fam_rows

    out = pd.DataFrame(rows).round(4)
    out.to_csv(os.path.join(R, "stats_pervideo.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
