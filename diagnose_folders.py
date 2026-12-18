"""
Folder-consistency diagnostic for several models (Reviewer M3b), plus the
per-sentence summary requested in the minor comments.

    python diagnose_folders.py

For every WRONG test prediction it checks whether the predicted sentence has a
training video stored under the same recording folder as the test video
(A), and compares this with the rate expected if the wrong label were drawn
uniformly from the other sentences (B): for each error, B is the share of the
other sentences that have a training video in that folder; B is the mean over
errors. A >> B means errors follow the recording session.
Writes results/folder_diagnostic.csv and results/per_sentence_summary.csv.
"""

import os
import json

import numpy as np
import pandas as pd

import config as C

R = C.RESULTS_DIR
MODELS = [
    ("RGB clip model, Transformer (fold 0, clips)", "main", [0]),
    ("RGB EfficientViT-B0 + Transformer (whole video)", "kpabl2_rgb_efficientvit", range(5)),
    ("RGB EfficientViT-B0 + BiGRU (whole video)", "kprev_rgb_bigru", range(5)),
    ("Keypoints + BiGRU (final model)", "kpabl2_bigru", range(5)),
]


def folder_of(v):
    return str(v).split("_", 1)[1]


def run_dir(prefix, f):
    return os.path.join(R, "main_f0_s42" if prefix == "main" else f"{prefix}_f{f}")


def main():

    split = pd.read_csv(C.SPLITS_CSV)
    classes = sorted(split["label"].unique())
    rows = []

    for name, prefix, folds in MODELS:
        hits, expected, n_err, n_pred, unit = [], [], 0, 0, "videos"
        for f in folds:
            d = run_dir(prefix, f)
            p = os.path.join(d, "test_predictions.csv")
            if not os.path.exists(p):
                break
            with open(os.path.join(d, "metrics.json")) as fh:
                fold = json.load(fh)["args"]["fold"]
            pred = pd.read_csv(p)
            if "clip_id" in pred.columns:
                unit = "clips"
            tr = split[split[f"split_f{fold}"] == "train"].drop_duplicates("video_id")
            fpc = tr.groupby("label")["video_id"].apply(lambda s: set(folder_of(v) for v in s)).to_dict()
            wrong = pred[pred["pred"] != pred["label"]]
            n_err += len(wrong)
            n_pred += len(pred)
            for r in wrong.itertuples():
                k = folder_of(r.video_id)
                hits.append(k in fpc.get(r.pred, set()))
                expected.append(np.mean([k in fpc.get(c, set()) for c in classes if c != r.label]))
        else:
            rows.append({"model": name, "unit": unit, "test_predictions": n_pred, "errors": n_err,
                         "errors_to_same_folder_pct": round(100 * np.mean(hits), 1),
                         "expected_if_random_pct": round(100 * np.mean(expected), 1)})
            continue
        print("skipped (missing runs):", name)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(R, "folder_diagnostic.csv"), index=False)
    print(out.to_string(index=False))

    # ---------------- per-sentence summary of the final model (seed 42, 5 splits)
    preds = []
    for f in range(5):
        p = os.path.join(R, f"kpabl2_bigru_f{f}", "test_predictions.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            d["fold"] = f
            preds.append(d)
    if preds:
        P = pd.concat(preds)
        P["ok"] = (P["pred"] == P["label"]).astype(int)
        pc = P.groupby("label").agg(predictions=("ok", "size"), distinct_videos=("video_id", "nunique"),
                                    correct=("ok", "sum"))
        pc["accuracy_pct"] = 100 * pc["correct"] / pc["predictions"]
        pc.to_csv(os.path.join(R, "per_sentence_summary.csv"))
        print(f"\nTest predictions: {len(P)}, distinct test videos: {P['video_id'].nunique()}, "
              f"sentences tested: {len(pc)}")
        print(f"Sentences with a repeated test video: {(pc['distinct_videos'] < pc['predictions']).sum()}")
        print(f"Sentences with non-zero accuracy: {(pc['accuracy_pct'] > 0).sum()}, "
              f"always correct: {(pc['accuracy_pct'] == 100).sum()}, "
              f"median per-sentence accuracy: {pc['accuracy_pct'].median():.1f}%")


if __name__ == "__main__":
    main()
