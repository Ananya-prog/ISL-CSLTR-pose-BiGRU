"""
Audit of the downloaded ISL-CSLTR copy, for the paper's dataset section.

    python dataset_audit.py

Published description (Mendeley Data, DOI 10.17632/kcmpdxky7p.1):
    100 sentences, 700 videos, 7 signers, 18,863 sentence-level frames,
    1,036 word-level images.

This script counts what is actually present in YOUR copy:
  * sentence folders in Frames_Sentence_Level
  * video (frame) folders per sentence, empty folders, unreadable images
  * frames per video and videos shorter than the 16-frame minimum
  * if present next to it: raw sentence videos (Videos_Sentence_Level or
    similar) that cannot be opened / have zero frames, and word-level images
  * how each sentence's video folders are numbered (1..7 = signer slots)
Writes results/dataset_audit.md and results/dataset_audit_videos.csv
"""

import os
import re
from collections import Counter

import pandas as pd
from PIL import Image

from config import DATASET_PATH, MIN_FRAMES, RESULTS_DIR

IMG = (".jpg", ".jpeg", ".png")
VID = (".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".wmv")

PUBLISHED = {"sentences": 100, "videos": 700, "signers": 7,
             "sentence_frames": 18863, "word_images": 1036}


def readable(path):
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def audit_frames():
    rows = []
    sentences = sorted(d for d in os.listdir(DATASET_PATH)
                       if os.path.isdir(os.path.join(DATASET_PATH, d)))
    stray = [f for f in os.listdir(DATASET_PATH)
             if not os.path.isdir(os.path.join(DATASET_PATH, f))]

    for s in sentences:
        sp = os.path.join(DATASET_PATH, s)
        videos = sorted(d for d in os.listdir(sp) if os.path.isdir(os.path.join(sp, d)))
        if not videos:
            rows.append({"sentence": s, "video": None, "files": 0, "images": 0,
                         "unreadable": 0, "status": "sentence folder has no video folders"})
        for v in videos:
            vp = os.path.join(sp, v)
            files = os.listdir(vp)
            imgs = [f for f in files if f.lower().endswith(IMG)]
            bad = sum(not readable(os.path.join(vp, f)) for f in imgs)
            good = len(imgs) - bad
            if len(imgs) == 0:
                status = "empty (no images)"
            elif bad == len(imgs):
                status = "all images unreadable"
            elif good < MIN_FRAMES:
                status = f"too short (<{MIN_FRAMES} frames)"
            else:
                status = "usable"
            rows.append({"sentence": s, "video": v, "files": len(files), "images": len(imgs),
                         "unreadable": bad, "status": status})
    return sentences, pd.DataFrame(rows), stray


def audit_raw_videos(root):
    """Look for raw video files anywhere next to Frames_Sentence_Level."""
    found = []
    for dirpath, _, files in os.walk(root):
        if os.path.abspath(dirpath).startswith(os.path.abspath(DATASET_PATH)):
            continue
        for f in files:
            if f.lower().endswith(VID):
                found.append(os.path.join(dirpath, f))
    if not found:
        return None
    import cv2
    rows = []
    for p in found:
        cap = cv2.VideoCapture(p)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        rows.append({"path": os.path.relpath(p, root), "opens": bool(ok), "frame_count": n,
                     "size_kb": round(os.path.getsize(p) / 1024, 1)})
    return pd.DataFrame(rows)


def count_word_images(root):
    total, dirs = 0, []
    for dirpath, _, files in os.walk(root):
        if "word" in dirpath.lower():
            n = sum(f.lower().endswith(IMG) for f in files)
            if n:
                total += n
                dirs.append(dirpath)
    return total


def main():
    sentences, df, stray = audit_frames()
    root = os.path.dirname(os.path.abspath(DATASET_PATH))
    raw = audit_raw_videos(root)
    words = count_word_images(root)

    usable = df[df["status"] == "usable"]
    folder_counts = df.dropna(subset=["video"]).groupby("sentence").size()
    usable_counts = usable.groupby("sentence").size().reindex(sentences, fill_value=0)
    names = Counter(df["video"].dropna())

    out = []
    p = out.append
    p("# ISL-CSLTR: published vs. downloaded copy\n")
    p("| Item | Published | Found in download | Usable (>= %d readable frames) |" % MIN_FRAMES)
    p("|---|---|---|---|")
    p(f"| Sentence classes | {PUBLISHED['sentences']} | {len(sentences)} | "
      f"{int((usable_counts > 0).sum())} |")
    p(f"| Sentence videos (frame folders) | {PUBLISHED['videos']} | {int(df['video'].notna().sum())} | "
      f"{len(usable)} |")
    p(f"| Sentence-level frames | {PUBLISHED['sentence_frames']:,} | {int(df['images'].sum()):,} | "
      f"{int((usable['images'] - usable['unreadable']).sum()):,} |")
    p(f"| Word-level images | {PUBLISHED['word_images']:,} | {words:,} | not used |")
    if raw is not None:
        p(f"| Raw sentence video files | - | {len(raw)} | {int(raw['opens'].sum())} open correctly |")
    p("")
    p("## Problems found")
    for status, n in df["status"].value_counts().items():
        if status != "usable":
            p(f"- {status}: {n}")
    p(f"- unreadable image files (total): {int(df['unreadable'].sum())}")
    if stray:
        p(f"- non-folder files directly in Frames_Sentence_Level: {len(stray)} ({', '.join(stray[:5])})")
    if raw is not None and (~raw["opens"]).any():
        p(f"- raw videos that do not open: {int((~raw['opens']).sum())}")
    p("")
    p("## Videos per sentence")
    vc = usable_counts.value_counts().sort_index()
    for k, v in vc.items():
        p(f"- {v} sentences have {k} usable videos")
    low = usable_counts[usable_counts < 3]
    if len(low):
        p("Sentences with fewer than 3 usable videos (cannot be in every split):")
        for s, n in low.items():
            p(f"  - '{s}': {n}")
    p("")
    p("## Video folder names (signer slots)")
    p(", ".join(f"'{k}': {v}" for k, v in sorted(names.items(), key=lambda x: str(x[0]))))
    p("")
    p("## Frames per usable video")
    fr = usable["images"] - usable["unreadable"]
    p(f"mean {fr.mean():.1f}, median {fr.median():.0f}, min {fr.min()}, max {fr.max()}")
    p("")
    p("## Not usable (sentence / video / reason)")
    for r in df[df["status"] != "usable"].itertuples():
        p(f"- {r.sentence} / {r.video} / {r.status} (images {r.images}, unreadable {r.unreadable})")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    df.to_csv(os.path.join(RESULTS_DIR, "dataset_audit_videos.csv"), index=False)
    if raw is not None:
        raw.to_csv(os.path.join(RESULTS_DIR, "dataset_audit_raw_videos.csv"), index=False)
    with open(os.path.join(RESULTS_DIR, "dataset_audit.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("\n".join(out[:40]))
    print("\nFull report: results/dataset_audit.md")


if __name__ == "__main__":
    main()
