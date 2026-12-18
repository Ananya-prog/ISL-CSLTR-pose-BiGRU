"""
Step 3: extract frozen backbone features ONCE per backbone.

    python extract_features.py --backbone efficientvit_b0
    python extract_features.py --backbone resnet18      # for the ablation baseline

Saves saved_features/<backbone>.pt containing
    features : [N, 16, D] float16 (raw backbone output, before projection)
    clip_ids : [N]
"""

import os
import argparse
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader

from config import DEVICE, FEATURE_BATCH_SIZE, NUM_WORKERS, FEATURE_DIR, PRETRAINED
from dataset import ISLDataset
from feature_extractor import BackboneExtractor


def extract_features(backbone):

    os.makedirs(FEATURE_DIR, exist_ok=True)
    device = torch.device(DEVICE)

    dataset = ISLDataset()

    loader = DataLoader(
        dataset,
        batch_size=FEATURE_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(NUM_WORKERS > 0)
    )

    model = BackboneExtractor(backbone, PRETRAINED).to(device)

    all_feats, all_ids = [], []

    for frames, clip_ids in tqdm(loader, ncols=100, desc=backbone):

        frames = frames.to(device, non_blocking=True)

        if device.type == "cuda":
            with torch.amp.autocast(device_type="cuda"):
                feats = model(frames)
        else:
            feats = model(frames)

        all_feats.append(feats.half().cpu())
        all_ids.append(clip_ids)

    features = torch.cat(all_feats)
    clip_ids = torch.cat(all_ids)

    save_path = os.path.join(FEATURE_DIR, f"{backbone}.pt")

    torch.save({"features": features,
                "clip_ids": clip_ids,
                "backbone": backbone,
                "backbone_params": model.num_params()}, save_path)

    print("Saved", tuple(features.shape), "to", save_path)


if __name__ == "__main__":

    import torch.multiprocessing as mp
    mp.freeze_support()

    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="efficientvit_b0")
    args = parser.parse_args()

    extract_features(args.backbone)
