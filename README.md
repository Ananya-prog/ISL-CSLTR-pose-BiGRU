# Sentence-level Indian Sign Language recognition on ISL-CSLTR: video- and signer-disjoint evaluation with a pose-based BiGRU

Code, split files and result tables for the paper

> A. Sharma, P. Goel and R. Singh, "[[paper title]]," *International Journal of Advanced Computer Science and Applications (IJACSA)*, [[year, volume, issue]].

The study shows that clip-level random splitting with oversampling inflates accuracy on ISL-CSLTR (99.64% of test videos),
re-evaluates the task with five rotating video-disjoint splits and a leave-one-signer-out protocol, and proposes a
lightweight keypoint model (MediaPipe Holistic + 2-layer BiGRU + attention pooling, 282,466 parameters) that reaches
43.75 ± 3.12% top-1 accuracy on unseen videos and 43.70% on unseen signers.

## Contents

| Path | What it is |
|---|---|
| `*.py` (top folder) | All code: data audit, splits, keypoint extraction, training, baselines, statistics, figures, live demo |
| `Expanded_Dataset/clips.csv` | Index of every usable sequence and its 16-frame clips |
| `Expanded_Dataset/clips_split.csv` | Five rotating video-disjoint splits (columns `split_f0` ... `split_f4`) |
| `Expanded_Dataset/clips_split_lofo.csv` | Leave-one-signer-out splits (columns `split_f0` ... `split_f6`; recording folder = signer) |
| `results/dataset_audit.md` | Audit of the downloaded archive against the published description |
| `results/dataset_audit_videos.csv` | Every frame sequence with its frame count and status; sequences whose status is not `usable` are the excluded ones (fewer than 16 frames) |
| `results/*.csv`, `results/*.md` | Result tables used in the paper |
| `results/<run>/metrics.json` | Settings and metrics of every training run |
| `paper_figures/` | Scripts that draw Fig. 1, Fig. 2 and the revised Figs. 3, 5, 6 and 7 |

The video paths inside the split CSVs point to the authors' local copy of the dataset; only the `video_id`, `label` and
split columns are needed to reproduce the splits.

## Data

The ISL-CSLTR corpus is **not** included. Download it from Mendeley Data
(Elakkiya and Natarajan, doi: [10.17632/kcmpdxky7p.1](https://doi.org/10.17632/kcmpdxky7p.1)) and set `DATASET_PATH`
in `config.py` to its `Frames_Sentence_Level` folder. Only the sentence-level frame release is used.

## Setup

Tested on Windows 11, Python 3.8, NVIDIA GeForce MX230 (2 GB), Intel Core i5-1035G1, 16 GB RAM.

```
pip install -r requirements.txt
```

MediaPipe **0.8.9** is required: the code uses the legacy `mp.solutions.holistic` API, which newer MediaPipe releases removed.

## Reproducing the paper

Run from the top folder, in this order.

| Step | Command | Produces |
|---|---|---|
| 1. Audit the archive | `python dataset_audit.py` | Table III, `results/dataset_audit*.{md,csv}` |
| 2. Index sequences and clips | `python dataset_expander.py` | `Expanded_Dataset/clips.csv` |
| 3. Video-disjoint splits | `python make_splits.py` | `Expanded_Dataset/clips_split.csv` |
| 4. Leave-one-signer-out splits | `python make_splits_lofo.py` | `Expanded_Dataset/clips_split_lofo.csv` |
| 5. Keypoints | `python extract_keypoints.py` then `python build_video_sequences.py` | `saved_features/keypoints*.pt` |
| 6. RGB embeddings (baselines) | `python extract_features.py --backbone efficientvit_b0` then `python build_video_sequences.py --backbone efficientvit_b0` | `saved_features/efficientvit_b0*.pt` |
| 7. Encoder comparison and ablations | `python run_kp_experiments.py ablation`, `... depth`, `... heads` | Tables VI–VII, Figs. 5–6 |
| 8. Final model (5 splits × 3 seeds) | `python run_kp_experiments.py final bigru` | Main result, Fig. 4 |
| 9. Clip-level vs video-disjoint protocol | `python run_experiments.py main` and `python reproduce_leaky.py` | Table V, Fig. 3 |
| 10. Baselines, leave-one-signer-out, summary | `python run_review.py` | Table IX, `results/review_*.csv` |
| 11. Aspect-ratio sensitivity | `python fix_aspect.py`, then `train_kp.py --backbone keypoints_ar` on the LOFO splits (see `fix_aspect.py`) | Table IX, AR column |
| 12. Statistics | `python stats_pervideo.py` | Table VIII |
| 13. Signer-shortcut diagnostic | `python diagnose_folders.py` | Section VI-B, per-sentence summary |
| 14. Transformer validation curves | `python val_depth_heads.py` | Fig. 6 |
| 15. Speed | `python benchmark_kp.py --ckpt results/kpabl2_bigru_f0/best.pth` | Table XI |
| 16. Figures | `python make_figures.py --final bigru`; `cd paper_figures` and run the three scripts | Figs. 1–8 |

All shared training settings are the defaults of `train_kp.py` (AdamW, learning rate 1e-3, weight decay 0.05,
at most 60 epochs, patience 10, 32 time steps, 5 test-time offsets).

## Live demonstration

```
python live_dashboard.py --ckpt results/kpabl2_bigru_f0/best.pth --targets targets.txt
```

SPACE starts and stops a sentence, C toggles continuous mode, S saves a screenshot, Q quits. The confidence shown is
the raw (uncalibrated) softmax output, and live accuracy was not evaluated with native signers.

## Licence

Code: MIT licence (see `LICENSE`). The ISL-CSLTR data remain under the licence of their authors.
