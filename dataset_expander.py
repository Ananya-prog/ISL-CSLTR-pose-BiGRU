"""
Step 1: build clips from EVERY sentence folder.

Changes from the old version:
  * MAX_CLIPS cap removed. The old cap stopped after 3,000 clips, so only
    the first 38 sentence folders (alphabetically) were ever used.
  * Each row records video_id, so splits can be made by video.
  * Videos shorter than MIN_FRAMES are counted and reported.
"""

import os
import re
import pandas as pd

from config import (
    DATASET_PATH,
    EXPANDED_DATASET,
    CLIPS_CSV,
    CLIP_LENGTH,
    MIN_FRAMES,
    WINDOW_OVERLAPS,
    START_OFFSETS,
    TEMPORAL_STRIDES
)


def get_sorted_frames(video_path):

    frames = [
        f for f in os.listdir(video_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    def extract_number(filename):
        numbers = re.findall(r"\d+", os.path.splitext(filename)[0])
        return int(numbers[-1]) if numbers else 0

    frames.sort(key=extract_number)

    return frames


def expand_dataset():

    os.makedirs(EXPANDED_DATASET, exist_ok=True)

    rows = []
    clip_id = 0
    n_videos = 0
    skipped_short = []

    sentence_folders = sorted([
        f for f in os.listdir(DATASET_PATH)
        if os.path.isdir(os.path.join(DATASET_PATH, f))
    ])

    print("=" * 60)
    print("Creating Expanded Dataset (all classes, no cap)")
    print("=" * 60)

    for label, sentence in enumerate(sentence_folders):

        sentence_path = os.path.join(DATASET_PATH, sentence)

        video_folders = sorted([
            f for f in os.listdir(sentence_path)
            if os.path.isdir(os.path.join(sentence_path, f))
        ])

        for video in video_folders:

            video_path = os.path.join(sentence_path, video)
            frames = get_sorted_frames(video_path)
            total_frames = len(frames)

            if total_frames < MIN_FRAMES:
                skipped_short.append(video_path)
                continue

            n_videos += 1
            video_id = f"{label:03d}_{video}"
            generated = set()

            for overlap in WINDOW_OVERLAPS:

                step = max(1, CLIP_LENGTH - overlap)

                for offset in START_OFFSETS:

                    for temporal_stride in TEMPORAL_STRIDES:

                        start = offset

                        while True:

                            indices = [
                                start + i * temporal_stride
                                for i in range(CLIP_LENGTH)
                            ]

                            if indices[-1] >= total_frames:
                                break

                            key = tuple(indices)

                            if key not in generated:

                                generated.add(key)

                                rows.append({
                                    "clip_id": clip_id,
                                    "sentence": sentence,
                                    "label": label,
                                    "video_id": video_id,
                                    "video_path": video_path,
                                    "indices": " ".join(map(str, indices)),
                                    "total_frames": total_frames,
                                    "overlap": overlap,
                                    "offset": offset,
                                    "temporal_stride": temporal_stride
                                })

                                clip_id += 1

                            start += step

    df = pd.DataFrame(rows)
    df.to_csv(CLIPS_CSV, index=False)

    per_class = df.groupby("label").size()
    per_video = df.groupby("video_id").size()

    print("\nDataset Expansion Completed")
    print("=" * 60)
    print("Sentence folders    :", len(sentence_folders))
    print("Classes with clips  :", df["label"].nunique())
    print("Videos used         :", n_videos)
    print("Videos < 16 frames  :", len(skipped_short))
    for p in skipped_short:
        print("   skipped:", p)
    print("Total clips         :", len(df))
    print("Clips per video     : mean %.1f, min %d, max %d"
          % (per_video.mean(), per_video.min(), per_video.max()))
    print("Clips per class     : mean %.1f, min %d, max %d"
          % (per_class.mean(), per_class.min(), per_class.max()))
    print("Mean frames / video : %.1f"
          % df.drop_duplicates("video_id")["total_frames"].mean())
    print("Saved at            :", CLIPS_CSV)
    print("=" * 60)


if __name__ == "__main__":
    expand_dataset()
