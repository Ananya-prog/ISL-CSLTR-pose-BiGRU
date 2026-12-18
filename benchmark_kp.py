"""
Measured cost of the keypoint model (for the paper's efficiency table).

    python benchmark_kp.py --ckpt results/kpmainhs_f0_s42/best.pth

Reports
  * trainable parameters and FLOPs of the model for one sentence (32 steps)
  * model latency per sentence on GPU and CPU (median / p95 over 200 runs)
  * MediaPipe Holistic time per frame, measured on 200 real ISL-CSLTR frames
    (CPU, model_complexity=1, same settings as extraction and the live app)
  * frames per second the pipeline can sustain = 1000 / MediaPipe ms
Writes results/benchmark_kp.json
"""

import os
import re
import json
import time
import argparse

import cv2
import numpy as np
import pandas as pd
import torch

import config as C
from model import ISLTransformer, count_parameters
from benchmark import count_flops, time_it


def mediapipe_ms(n=200):

    import mediapipe as mp

    df = pd.read_csv(C.CLIPS_CSV).drop_duplicates("video_path")
    vids = df.sample(n=min(20, len(df)), random_state=C.SEED)["video_path"]
    per_frame = []

    for vp in vids:
        files = sorted([f for f in os.listdir(vp) if f.lower().endswith((".jpg", ".jpeg", ".png"))],
                       key=lambda f: int((re.findall(r"\d+", f) or ["0"])[-1]))
        with mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=1) as h:
            for i, f in enumerate(files[: max(1, n // len(vids))]):
                img = cv2.cvtColor(cv2.imread(os.path.join(vp, f)), cv2.COLOR_BGR2RGB)
                t = time.perf_counter()
                h.process(img)
                if i > 0:                       # first frame includes tracker start-up
                    per_frame.append((time.perf_counter() - t) * 1000)

    return {"frames_timed": len(per_frame), "median_ms": float(np.median(per_frame)),
            "p95_ms": float(np.percentile(per_frame, 95)),
            "max_sustainable_fps": float(1000 / np.median(per_frame))}


def main(ckpt):

    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = state["model_config"]
    model = ISLTransformer(**cfg).eval()
    model.load_state_dict(state["model_state_dict"])

    T = state.get("frames", 32)
    x = torch.randn(1, T, cfg["in_dim"])

    out = {"checkpoint": ckpt, "input": f"1 x {T} x {cfg['in_dim']}",
           "handshape": state.get("handshape", False), "velocity": state.get("velocity", True),
           "params": count_parameters(model), "flops_per_sentence": count_flops(model, x),
           "model_latency": {}}

    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    for dev in devices:
        m, xx = model.to(dev), x.to(dev)
        with torch.no_grad():
            r = time_it(lambda: m(xx), dev)
        r["device_name"] = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
        out["model_latency"][dev.type] = r

    print("Timing MediaPipe Holistic on dataset frames ...")
    out["mediapipe_holistic_cpu"] = mediapipe_ms()

    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(C.RESULTS_DIR, "benchmark_kp.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.join(C.RESULTS_DIR, "kpmain_f0_s42", "best.pth"))
    main(p.parse_args().ckpt)
