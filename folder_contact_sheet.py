"""
Visual check of whether recording folder k is the same signer across sentences
(Reviewer M3c).

    python folder_contact_sheet.py

Builds results/folder_contact_sheet.jpg: rows = 6 randomly chosen sentences,
columns = recording folders 1..7, each cell the middle frame of that video.
Look along each COLUMN: if the same person appears in every row of a column,
folder number identifies the signer. Nothing is uploaded or stored elsewhere.
"""

import os
import re
import random

import pandas as pd
from PIL import Image, ImageDraw

from config import CLIPS_CSV, RESULTS_DIR

CELL = 150


def middle_frame(path):
    files = sorted([f for f in os.listdir(path) if f.lower().endswith((".jpg", ".jpeg", ".png"))],
                   key=lambda f: int((re.findall(r"\d+", f) or ["0"])[-1]))
    return Image.open(os.path.join(path, files[len(files) // 2])).convert("RGB")


def main():
    df = pd.read_csv(CLIPS_CSV).drop_duplicates("video_id")
    df["folder"] = df["video_id"].str.split("_", n=1).str[1]
    folders = sorted(df["folder"].unique(), key=lambda s: (len(s), s))
    full = [s for s, g in df.groupby("sentence") if g["folder"].nunique() == len(folders)]
    random.seed(3)
    sentences = random.sample(full, min(6, len(full)))

    sheet = Image.new("RGB", (CELL * (len(folders) + 1), CELL * (len(sentences) + 1)), "white")
    draw = ImageDraw.Draw(sheet)
    for j, f in enumerate(folders):
        draw.text((CELL * (j + 1) + 50, 60), f"folder {f}", fill="black")
    for i, s in enumerate(sentences):
        draw.text((5, CELL * (i + 1) + 60), s[:22], fill="black")
        g = df[df["sentence"] == s].set_index("folder")
        for j, f in enumerate(folders):
            im = middle_frame(g.loc[f, "video_path"])
            im.thumbnail((CELL - 6, CELL - 6))
            sheet.paste(im, (CELL * (j + 1) + 3, CELL * (i + 1) + 3))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "folder_contact_sheet.jpg")
    sheet.save(out, quality=90)
    print("Saved", out, "- sentences:", sentences)


if __name__ == "__main__":
    main()
