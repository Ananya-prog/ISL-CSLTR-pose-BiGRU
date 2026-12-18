"""
Frame loader used only for one-off feature extraction.

The old train-time augmentations (RandomCrop, flip, ColorJitter, rotation)
were never applied, because features were extracted with train=False.
They are removed here so the code matches what the paper can claim.
"""

import os
import re
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms

from config import IMAGE_SIZE, CLIPS_CSV, CLIP_LENGTH


class ISLDataset(Dataset):

    def __init__(self, csv_path=CLIPS_CSV):

        self.data = pd.read_csv(csv_path)

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        self._frame_cache = {}

        print("Clips to extract:", len(self.data))

    def __len__(self):
        return len(self.data)

    def get_sorted_frames(self, video_path):

        if video_path not in self._frame_cache:

            files = [
                f for f in os.listdir(video_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]

            def extract_number(filename):
                numbers = re.findall(r"\d+", os.path.splitext(filename)[0])
                return int(numbers[-1]) if numbers else 0

            files.sort(key=extract_number)
            self._frame_cache[video_path] = files

        return self._frame_cache[video_path]

    def __getitem__(self, idx):

        row = self.data.iloc[idx]
        video_path = row["video_path"]
        indices = list(map(int, str(row["indices"]).split()))
        frame_files = self.get_sorted_frames(video_path)

        images = [
            self.transform(
                Image.open(os.path.join(video_path, frame_files[i])).convert("RGB")
            )
            for i in indices
        ]

        frames = torch.stack(images)

        assert frames.shape[0] == CLIP_LENGTH

        return frames, int(row["clip_id"])
