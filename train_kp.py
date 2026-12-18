"""
Improved model: whole-video sentence classification on keypoints.

    python train_kp.py                         # keypoints, fold 0, seed 42
    python train_kp.py --fold 2 --seed 7
    python train_kp.py --handshape             # + wrist-relative hand shape
    python train_kp.py --no_aug                # ablations
    python train_kp.py --no_velocity
    python train_kp.py --no_pe
    python train_kp.py --temporal lstm --pooling mean --head linear
    python train_kp.py --backbone efficientvit_b0     # RGB comparison, same protocol

Needs saved_features/<backbone>_videos.pt (build_video_sequences.py).

What is different from train.py:
  * one sample = one whole video (32 frames spread over the sentence)
  * keypoint augmentation + velocity features
  * best checkpoint = highest validation accuracy (ties -> lower val loss)
  * test-time: average of 5 fixed frame-position offsets per test video
Results: results/<tag>/metrics.json ("test_video"), test_predictions.csv,
confusion_video.npy, history.csv, best.pth
"""

import os
import json
import time
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix

import config as C
from model import ISLTransformer, count_parameters
from train import set_seed, metrics
from video_dataset import VideoDataset


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="keypoints")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=C.SEED)
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--no_aug", action="store_true")
    p.add_argument("--no_velocity", action="store_true")
    p.add_argument("--no_pe", action="store_true")
    p.add_argument("--handshape", action="store_true", help="add wrist-relative hand-shape features")
    p.add_argument("--no_face", action="store_true", help="zero pose landmarks 0-10 (face points)")
    p.add_argument("--splits", default=C.SPLITS_CSV, help="split file (default video-disjoint; LOFO file for leave-one-folder-out)")
    p.add_argument("--temporal", default="transformer", choices=["transformer", "lstm", "bigru", "tcn", "stgcn"])
    p.add_argument("--pooling", default="attention", choices=["attention", "mean"])
    p.add_argument("--head", default="residual", choices=["residual", "linear"])
    p.add_argument("--layers", type=int, default=C.NUM_LAYERS)
    p.add_argument("--heads", type=int, default=C.NUM_HEADS)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--repeats", type=int, default=10, help="samples per training video per epoch")
    p.add_argument("--tta", type=int, default=5, help="test-time frame offsets averaged")
    p.add_argument("--tag", default=None)
    return p.parse_args(argv)


@torch.no_grad()
def predict_videos(model, args, split, device, n_offsets):
    """Average softmax over n fixed sampling offsets. Returns probs, labels, dataset."""
    offsets = [(k + 0.5) / n_offsets for k in range(n_offsets)]
    model.eval()
    total, labels, ds = None, None, None
    for off in offsets:
        ds = VideoDataset(args.backbone, split, args.fold, args.frames, train=False,
                          velocity=not args.no_velocity, offset=off,
                          handshape=args.handshape, splits_csv=args.splits, no_face=args.no_face)
        probs = []
        for x, y, _ in DataLoader(ds, batch_size=64):
            probs.append(torch.softmax(model(x.to(device)).float(), 1).cpu())
        p = torch.cat(probs)
        total = p if total is None else total + p
        labels = ds.labels
    return (total / len(offsets)).numpy(), labels.numpy(), ds


def run(args):

    set_seed(args.seed)
    device = torch.device(C.DEVICE)

    tag = args.tag or (f"kp_{args.backbone}_{args.temporal}_{args.pooling}_{args.head}"
                       f"{'_noaug' if args.no_aug else ''}{'_novel' if args.no_velocity else ''}"
                       f"{'_nope' if args.no_pe else ''}{'_hs' if args.handshape else ''}{'_noface' if args.no_face else ''}_L{args.layers}_H{args.heads}"
                       f"_f{args.fold}_s{args.seed}")
    out_dir = os.path.join(C.RESULTS_DIR, tag)
    os.makedirs(out_dir, exist_ok=True)

    train_ds = VideoDataset(args.backbone, "train", args.fold, args.frames, train=True,
                            augment=not args.no_aug, velocity=not args.no_velocity,
                            repeats=args.repeats, handshape=args.handshape,
                            splits_csv=args.splits, no_face=args.no_face)
    val_ds = VideoDataset(args.backbone, "val", args.fold, args.frames,
                          velocity=not args.no_velocity, handshape=args.handshape,
                          splits_csv=args.splits, no_face=args.no_face)
    test_ds = VideoDataset(args.backbone, "test", args.fold, args.frames,
                           velocity=not args.no_velocity, handshape=args.handshape,
                           splits_csv=args.splits, no_face=args.no_face)

    num_classes = int(pd.read_csv(args.splits)["label"].max()) + 1

    model = ISLTransformer(train_ds.feature_dim, num_classes,
                           temporal=args.temporal, pooling=args.pooling, head=args.head,
                           use_pe=not args.no_pe, num_layers=args.layers,
                           num_heads=args.heads, dropout=args.dropout,
                           max_len=args.frames).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs,
                                                           eta_min=args.lr * 0.01)
    loader = DataLoader(train_ds, batch_size=C.BATCH_SIZE, shuffle=True,
                        num_workers=C.NUM_WORKERS, drop_last=False)

    print(f"\n[{tag}]  videos train/val/test = {len(train_ds.seqs)}/{len(val_ds)}/{len(test_ds)}"
          f"   input dim = {train_ds.feature_dim}   classes = {num_classes}")

    best = (-1.0, float("inf"))
    patience, history = 0, []
    ckpt = os.path.join(out_dir, "best.pth")
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):

        model.train()
        tr_loss, tr_ok, tr_n = 0.0, 0, 0
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(y)
            tr_ok += (logits.argmax(1) == y).sum().item()
            tr_n += len(y)
        scheduler.step()

        vp, vy, _ = predict_videos(model, args, "val", device, 1)
        val_acc = float((vp.argmax(1) == vy).mean())
        val_loss = float(-np.log(vp[np.arange(len(vy)), vy] + 1e-12).mean())

        history.append(dict(epoch=epoch, train_loss=tr_loss / tr_n, train_acc=tr_ok / tr_n,
                            val_loss=val_loss, val_acc=val_acc))
        print(f"  ep {epoch:3d}  train {tr_loss / tr_n:.3f}/{100 * tr_ok / tr_n:5.1f}%  "
              f"val {val_loss:.3f}/{100 * val_acc:5.1f}%")

        if (val_acc, -val_loss) > (best[0], -best[1]):
            best, patience = (val_acc, val_loss), 0
            torch.save({"model_state_dict": model.state_dict(), "model_config": model.config,
                        "epoch": epoch, "backbone": args.backbone, "frames": args.frames,
                        "velocity": not args.no_velocity, "handshape": args.handshape,
                        "no_face": args.no_face}, ckpt)
        else:
            patience += 1
            if patience >= args.patience:
                print("  early stopping")
                break

    train_time = time.time() - t0
    pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)

    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])

    probs, y, ds = predict_videos(model, args, "test", device, args.tta)
    test_m = metrics(y, probs, num_classes)

    results = {"tag": tag, "args": vars(args), "best_epoch": state["epoch"],
               "best_val_acc": best[0], "train_time_s": train_time,
               "params": count_parameters(model), "test_video": test_m}

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)

    pd.DataFrame({"video_id": ds.video_ids, "label": y, "pred": probs.argmax(1),
                  "confidence": probs.max(1)}).to_csv(
        os.path.join(out_dir, "test_predictions.csv"), index=False)
    np.save(os.path.join(out_dir, "confusion_video.npy"),
            confusion_matrix(y, probs.argmax(1), labels=np.arange(num_classes)))

    print(f"  best epoch {state['epoch']}  (val acc {100 * best[0]:.1f}%)")
    print(f"  TEST video acc {100 * test_m['accuracy']:.2f}%  macro-F1 {100 * test_m['macro_f1']:.2f}%"
          f"  top-3 {100 * test_m.get('top3', float('nan')):.2f}%   ({test_m['n']} videos)")
    print(f"  trainable params {results['params']['total_trainable']:,}")

    return results


if __name__ == "__main__":
    run(parse_args())
