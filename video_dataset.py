"""
Whole-video samples for sentence classification.

Each sample is ONE video, represented by `frames` time steps spread across
the whole sentence (segment-based sampling): the video is cut into `frames`
equal segments and one frame is taken from each segment, at random in
training and at fixed positions in evaluation.

Keypoint layout (136 per frame, from extract_keypoints.py):
    [0:50]    25 pose points (x, y)
    [50:92]   21 left-hand points (x, y)
    [92:134]  21 right-hand points (x, y)
    [134:136] hand-present flags
Missing landmarks are stored as zeros and stay zero under augmentation.

Training augmentation (keypoints only), the same transform for all frames
of a sample:
    scale 0.85-1.15, rotation +/-10 deg, shift +/-0.10 (shoulder widths),
    Gaussian jitter sigma 0.01 per point.
Hand shape (optional, --handshape): each hand's 21 points relative to its
own wrist, divided by the wrist-to-middle-knuckle distance, so finger
configuration is visible independently of where the hand is
-> +84 features (zeros when the hand is missing).
Processing order: extract and normalise every frame -> sample 32 steps ->
(no_face masking) -> augment -> velocity and hand shape on the 32 sampled steps.
Velocity is therefore the change between consecutive sampled steps, i.e. per
1/32 of the sentence duration, independent of the original frame rate.
Velocity: frame-to-frame differences of the (x, y) values are appended
(zero where a point is missing in either frame) -> 136 + 134 = 270 features.
"""

import math
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import FEATURE_DIR, SPLITS_CSV

N_XY = 134

_CACHE = {}


def load_videos(backbone):
    if backbone not in _CACHE:
        _CACHE[backbone] = torch.load(os.path.join(FEATURE_DIR, f"{backbone}_videos.pt"),
                                      map_location="cpu", weights_only=False)
    return _CACHE[backbone]


def segment_indices(T, n, train, offset=0.5):
    """n indices spread over a T-frame video."""
    edges = np.linspace(0, T, n + 1)
    if train:
        pos = edges[:-1] + np.random.rand(n) * (edges[1:] - edges[:-1])
    else:
        pos = edges[:-1] + offset * (edges[1:] - edges[:-1])
    return np.clip(np.floor(pos).astype(int), 0, T - 1)


def augment_keypoints(x):
    """x: [n, 136] float tensor."""
    xy = x[:, :N_XY].reshape(x.shape[0], -1, 2)
    present = (xy.abs().sum(-1, keepdim=True) > 0).float()

    s = np.random.uniform(0.85, 1.15)
    a = math.radians(np.random.uniform(-10, 10))
    R = torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=x.dtype)
    shift = torch.tensor(np.random.uniform(-0.10, 0.10, size=2), dtype=x.dtype)

    xy = (s * xy @ R.T + shift + 0.01 * torch.randn_like(xy)) * present

    out = x.clone()
    out[:, :N_XY] = xy.reshape(x.shape[0], -1)
    return out


def hand_shape(x):
    """x: [n, 136] -> [n, 84] wrist-relative, hand-size-normalised hand points."""
    out = []
    for start in (50, 92):
        h = x[:, start:start + 42].reshape(x.shape[0], 21, 2)
        present = (h.abs().sum((1, 2)) > 0).float()[:, None, None]
        rel = h - h[:, :1]
        size = rel[:, 9].norm(dim=-1).clamp_min(1e-3)[:, None, None]
        out.append((rel / size * present).reshape(x.shape[0], 42))
    return torch.cat(out, dim=1)


def add_velocity(x, keypoints):
    if keypoints:
        xy = x[:, :N_XY]
        present = (xy.reshape(x.shape[0], -1, 2).abs().sum(-1) > 0).float()
        both = (present[1:] * present[:-1]).repeat_interleave(2, dim=1)
        vel = torch.zeros_like(xy)
        vel[1:] = (xy[1:] - xy[:-1]) * both
    else:
        vel = torch.zeros_like(x)
        vel[1:] = x[1:] - x[:-1]
    return torch.cat([x, vel], dim=1)


class VideoDataset(Dataset):

    def __init__(self, backbone, split, fold, frames=32, train=False,
                 augment=True, velocity=True, repeats=1, offset=0.5, handshape=False,
                 splits_csv=SPLITS_CSV, no_face=False):

        blob = load_videos(backbone)
        df = pd.read_csv(splits_csv).drop_duplicates("video_id")
        df = df[df[f"split_f{fold}"] == split]

        self.video_ids = sorted(df["video_id"].tolist())
        self.seqs = [blob["videos"][v].float() for v in self.video_ids]
        self.labels = torch.tensor([blob["labels"][v] for v in self.video_ids])

        self.keypoints = backbone.startswith("keypoints")
        self.frames, self.train = frames, train
        self.augment = augment and train and self.keypoints
        self.velocity = velocity
        self.handshape = handshape and self.keypoints
        # no_face: zero MediaPipe pose landmarks 0-10 (nose, eyes, ears, mouth corners)
        self.no_face = no_face and self.keypoints
        self.repeats = repeats if train else 1
        self.offset = offset

        d = self.seqs[0].shape[1] if self.seqs else 0
        self.feature_dim = (d + (N_XY if self.keypoints else d) * int(velocity)
                            + 84 * int(self.handshape))

    def __len__(self):
        return len(self.seqs) * self.repeats

    def __getitem__(self, i):
        i = i % len(self.seqs)
        seq = self.seqs[i]
        x = seq[segment_indices(len(seq), self.frames, self.train, self.offset)]
        if self.no_face:
            x = x.clone()
            x[:, :22] = 0.0
        if self.augment:
            x = augment_keypoints(x)
        return build_input(x, self.keypoints, self.velocity, self.handshape), self.labels[i], i


def build_input(x, keypoints, velocity, handshape):
    """Same feature construction for training, testing and the live app."""
    hs = hand_shape(x) if handshape else None
    if velocity:
        x = add_velocity(x, keypoints)
    if hs is not None:
        x = torch.cat([x, hs], dim=1)
    return x
