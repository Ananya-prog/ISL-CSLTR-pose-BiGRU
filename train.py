"""
Step 4: train one model on one fold and evaluate it on the held-out TEST videos.

    python train.py                                  # full model, fold 0, seed 42
    python train.py --fold 3 --seed 7
    python train.py --temporal lstm --pooling mean --head linear --backbone resnet18
    python train.py --no_pe                          # positional-encoding ablation
    python train.py --layers 4 --heads 8

Fixes for the reviewer:
  * Best checkpoint chosen on VALIDATION loss; all reported numbers are on TEST.
  * Macro-averaged precision / recall / F1 (the old code used "weighted").
  * Clip-level AND video-level results. Video-level = average the softmax of
    all clips of a test video, then take argmax.
  * Every number is written to results/<tag>/metrics.json, and per-clip
    predictions to test_predictions.csv, so tables and figures can be
    regenerated from logs.
"""

import os
import json
import time
import random
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             top_k_accuracy_score, confusion_matrix)

import config as C
from dataloader import get_dataloaders
from model import ISLTransformer, count_parameters


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args(argv=None):

    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default=C.BACKBONE)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=C.SEED)
    p.add_argument("--temporal", default="transformer", choices=["transformer", "lstm"])
    p.add_argument("--pooling", default="attention", choices=["attention", "mean"])
    p.add_argument("--head", default="residual", choices=["residual", "linear"])
    p.add_argument("--no_pe", action="store_true")
    p.add_argument("--center", action="store_true",
                   help="subtract per-clip mean feature (removes static appearance)")
    p.add_argument("--layers", type=int, default=C.NUM_LAYERS)
    p.add_argument("--heads", type=int, default=C.NUM_HEADS)
    p.add_argument("--lr", type=float, default=C.LEARNING_RATE)
    p.add_argument("--epochs", type=int, default=C.EPOCHS)
    p.add_argument("--patience", type=int, default=C.PATIENCE)
    p.add_argument("--splits_csv", default=C.SPLITS_CSV,
                   help="split file (default: video-disjoint). reproduce_leaky.py passes the old protocol")
    p.add_argument("--tag", default=None)

    return p.parse_args(argv)


@torch.no_grad()
def predict(model, loader, device):

    model.eval()
    probs, labels, videos = [], [], []

    for x, y, v in loader:
        logits = model(x.to(device))
        probs.append(torch.softmax(logits.float(), 1).cpu())
        labels.append(y)
        videos.append(v)

    return torch.cat(probs).numpy(), torch.cat(labels).numpy(), torch.cat(videos).numpy()


def metrics(y_true, probs, num_classes):

    y_pred = probs.argmax(1)
    present = np.unique(y_true)          # macro over classes present in the test set

    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=present, average="macro", zero_division=0)

    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": p,
        "macro_recall": r,
        "macro_f1": f1,
        "n": int(len(y_true)),
        "n_classes": int(len(present))
    }

    if num_classes > 3:
        out["top3"] = top_k_accuracy_score(y_true, probs, k=3, labels=np.arange(num_classes))

    return out


def video_level(probs, labels, videos):
    """Average clip probabilities within each video."""
    vids = np.unique(videos)
    v_probs = np.stack([probs[videos == v].mean(0) for v in vids])
    v_labels = np.array([labels[videos == v][0] for v in vids])
    return v_probs, v_labels


def run(args):

    set_seed(args.seed)
    device = torch.device(C.DEVICE)

    tag = args.tag or (f"{args.backbone}_{args.temporal}_{args.pooling}_{args.head}"
                       f"{'_nope' if args.no_pe else ''}{'_center' if args.center else ''}_L{args.layers}_H{args.heads}"
                       f"_lr{args.lr:g}_f{args.fold}_s{args.seed}")

    out_dir = os.path.join(C.RESULTS_DIR, tag)
    os.makedirs(out_dir, exist_ok=True)

    train_loader, val_loader, test_loader = get_dataloaders(args.backbone, args.fold, args.splits_csv)

    all_labels = pd.read_csv(C.SPLITS_CSV)["label"]
    num_classes = int(all_labels.max()) + 1
    in_dim = train_loader.dataset.feature_dim

    model = ISLTransformer(
        in_dim, num_classes,
        temporal=args.temporal, pooling=args.pooling, head=args.head,
        use_pe=not args.no_pe, num_layers=args.layers, num_heads=args.heads,
        center=args.center
    ).to(device)

    # Class-weighted loss instead of duplicating clips
    if C.USE_CLASS_WEIGHTS:
        counts = torch.bincount(train_loader.dataset.labels, minlength=num_classes).float()
        weights = torch.where(counts > 0, counts.sum() / (num_classes * counts.clamp(min=1)),
                              torch.zeros_like(counts))
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    eval_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=C.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs,
                                                           eta_min=args.lr * 0.01)

    print(f"\n[{tag}]  train/val/test clips = {len(train_loader.dataset)}/"
          f"{len(val_loader.dataset)}/{len(test_loader.dataset)}   classes = {num_classes}")

    best_val_loss, patience, history = float("inf"), 0, []
    ckpt = os.path.join(out_dir, "best.pth")
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):

        model.train()
        tr_loss, tr_correct, tr_n = 0.0, 0, 0

        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(y)
            tr_correct += (logits.argmax(1) == y).sum().item()
            tr_n += len(y)

        scheduler.step()

        # Validation loss (unweighted) drives checkpoint selection
        val_probs, val_y, _ = predict(model, val_loader, device)
        val_loss = eval_criterion(torch.log(torch.tensor(val_probs).clamp_min(1e-12)),
                                  torch.tensor(val_y)).item() if len(val_y) else float("nan")
        val_acc = accuracy_score(val_y, val_probs.argmax(1)) if len(val_y) else float("nan")

        history.append(dict(epoch=epoch, train_loss=tr_loss / tr_n, train_acc=tr_correct / tr_n,
                            val_loss=val_loss, val_acc=val_acc,
                            lr=optimizer.param_groups[0]["lr"]))

        print(f"  ep {epoch:3d}  train {tr_loss / tr_n:.3f}/{100 * tr_correct / tr_n:5.1f}%  "
              f"val {val_loss:.3f}/{100 * val_acc:5.1f}%")

        if val_loss < best_val_loss:
            best_val_loss, patience = val_loss, 0
            torch.save({"model_state_dict": model.state_dict(), "model_config": model.config,
                        "epoch": epoch, "backbone": args.backbone}, ckpt)
        else:
            patience += 1
            if patience >= args.patience:
                print("  early stopping")
                break

    train_time = time.time() - t0
    pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)

    # ------------------------------------------------------------------
    # TEST evaluation with the best-validation-loss checkpoint
    # ------------------------------------------------------------------

    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])

    probs, y, v = predict(model, test_loader, device)
    clip_m = metrics(y, probs, num_classes)

    v_probs, v_y = video_level(probs, y, v)
    video_m = metrics(v_y, v_probs, num_classes)

    results = {
        "tag": tag, "args": vars(args), "best_epoch": state["epoch"],
        "train_time_s": train_time, "params": count_parameters(model),
        "test_clip": clip_m, "test_video": video_m
    }

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)

    ds = test_loader.dataset
    pd.DataFrame({
        "clip_id": ds.clip_ids, "video_id": ds.video_ids, "label": y,
        "pred": probs.argmax(1), "confidence": probs.max(1)
    }).to_csv(os.path.join(out_dir, "test_predictions.csv"), index=False)

    np.save(os.path.join(out_dir, "confusion_clip.npy"),
            confusion_matrix(y, probs.argmax(1), labels=np.arange(num_classes)))
    np.save(os.path.join(out_dir, "confusion_video.npy"),
            confusion_matrix(v_y, v_probs.argmax(1), labels=np.arange(num_classes)))

    print(f"  TEST clip  acc {100 * clip_m['accuracy']:.2f}%  macro-F1 {100 * clip_m['macro_f1']:.2f}%")
    print(f"  TEST video acc {100 * video_m['accuracy']:.2f}%  macro-F1 {100 * video_m['macro_f1']:.2f}%"
          f"   ({video_m['n']} videos)")
    print(f"  trainable params {results['params']['total_trainable']:,}")

    return results


if __name__ == "__main__":
    run(parse_args())
