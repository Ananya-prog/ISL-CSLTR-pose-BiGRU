"""
Loads cached features for one backbone and one split of one fold.
Returns (features [16, D], label, video_index) so that predictions can be
aggregated per video.
"""

import os
import torch
import pandas as pd
from torch.utils.data import Dataset

from config import FEATURE_DIR, SPLITS_CSV

_CACHE = {}


def _load(backbone):

    if backbone not in _CACHE:

        blob = torch.load(os.path.join(FEATURE_DIR, f"{backbone}.pt"),
                          map_location="cpu", weights_only=False)

        id_to_row = {int(c): i for i, c in enumerate(blob["clip_ids"].tolist())}
        _CACHE[backbone] = (blob["features"], id_to_row)

    return _CACHE[backbone]


class FeatureDataset(Dataset):

    def __init__(self, backbone, split, fold, splits_csv=SPLITS_CSV):

        features, id_to_row = _load(backbone)

        df = pd.read_csv(splits_csv)
        df = df[df[f"split_f{fold}"] == split].reset_index(drop=True)

        rows = torch.tensor([id_to_row[int(c)] for c in df["clip_id"]])

        self.features = features[rows].float()
        self.labels = torch.tensor(df["label"].values, dtype=torch.long)

        self.video_ids = df["video_id"].tolist()
        uniq = sorted(set(self.video_ids))
        self.video_index = torch.tensor([uniq.index(v) for v in self.video_ids])
        self.video_names = uniq

        self.clip_ids = df["clip_id"].tolist()
        self.feature_dim = self.features.shape[-1]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.features[i], self.labels[i], self.video_index[i]
