"""
Live demo + live evaluation for the keypoint model.

    python webcam_predict_kp.py --ckpt results/kpmainhs_f0_s42/best.pth --signer S1 --targets targets.txt

Keys
    SPACE  start / stop recording one sentence. On stop, the whole recorded
           segment is classified (same whole-sentence sampling as training)
           and logged as one trial.
    n / p  next / previous target sentence from --targets (one per line)
    c      continuous mode on/off (sliding window over the last --window frames)
    q      quit

Everything shown is measured: softmax confidence of the model, camera FPS,
MediaPipe time per frame and model time per prediction.
Log: results/live_kp_<time>.csv  ->  python live_eval.py "results/live_kp_*.csv"
"""

import os
import csv
import time
import argparse
from collections import deque, Counter

import cv2
import numpy as np
import pandas as pd
import torch
import mediapipe as mp

from config import DEVICE, CLIPS_CSV, RESULTS_DIR
from model import ISLTransformer
from extract_keypoints import frame_vector
from video_dataset import segment_indices, build_input

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default=os.path.join(RESULTS_DIR, "kpmain_f0_s42", "best.pth"))
p.add_argument("--signer", default="unknown")
p.add_argument("--targets", default=None, help="text file, one target sentence per line")
p.add_argument("--camera", type=int, default=0)
p.add_argument("--frame_skip", type=int, default=2,
               help="keep 1 of every N camera frames (dataset videos average ~30 frames per sentence)")
p.add_argument("--window", type=int, default=30, help="kept frames used in continuous mode")
p.add_argument("--min_conf", type=float, default=0.30)
args = p.parse_args()

device = torch.device(DEVICE)

state = torch.load(args.ckpt, map_location=device, weights_only=False)
model = ISLTransformer(**state["model_config"]).to(device).eval()
model.load_state_dict(state["model_state_dict"])
N_FRAMES = state.get("frames", 32)
VELOCITY = state.get("velocity", True)
HANDSHAPE = state.get("handshape", False)

names = (pd.read_csv(CLIPS_CSV).drop_duplicates("label").sort_values("label")["sentence"]
         .astype(str).str.strip().tolist())
targets = ([l.strip() for l in open(args.targets, encoding="utf-8") if l.strip()]
           if args.targets else [""])
target_i = 0


@torch.no_grad()
def classify(seq):
    x = torch.tensor(np.stack(seq), dtype=torch.float32)
    x = x[segment_indices(len(x), N_FRAMES, train=False)]
    x = build_input(x, True, VELOCITY, HANDSHAPE).unsqueeze(0).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    probs = torch.softmax(model(x).float(), 1)[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t) * 1000
    conf, idx = probs.max(0)
    return int(idx), float(conf), ms


os.makedirs(RESULTS_DIR, exist_ok=True)
log_path = os.path.join(RESULTS_DIR, time.strftime("live_kp_%Y%m%d_%H%M%S.csv"))
log_f = open(log_path, "w", newline="")
log = csv.writer(log_f)
log.writerow(["time", "signer", "target_sentence", "mode", "raw_prediction", "raw_confidence",
              "stable_prediction", "latency_ms", "keypoint_ms", "fps", "segment_frames"])

holistic = mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=1,
                                          min_detection_confidence=0.5,
                                          min_tracking_confidence=0.5)
draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(args.camera)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

buffer = deque(maxlen=args.window)
history = deque(maxlen=5)
segment, recording, continuous = [], False, False
center, scale = np.array([0.5, 0.5], np.float32), 0.25
cam_count, kept, fps, fps_t, fps_n = 0, 0, 0.0, time.time(), 0
kp_ms_hist = deque(maxlen=30)
shown = ("", 0.0, 0.0)

print("SPACE = record sentence, n/p = change target, c = continuous, q = quit")
print("Logging to", log_path)

while True:

    ok, frame = cap.read()
    if not ok:
        print("Cannot read camera")
        break

    fps_n += 1
    if time.time() - fps_t >= 1.0:
        fps, fps_t, fps_n = fps_n / (time.time() - fps_t), time.time(), 0

    t = time.perf_counter()
    res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    kp_ms_hist.append((time.perf_counter() - t) * 1000)
    vec, center, scale = frame_vector(res, center, scale)

    cam_count += 1
    if cam_count % args.frame_skip == 0:
        buffer.append(vec)
        kept += 1
        if recording:
            segment.append(vec)

        if continuous and len(buffer) >= 16 and kept % 6 == 0:
            idx, conf, ms = classify(list(buffer))
            stable = ""
            if conf >= args.min_conf:
                history.append(idx)
                c, n = Counter(history).most_common(1)[0]
                if n >= 3:
                    stable = names[c]
                    shown = (stable, conf, ms)
            log.writerow([f"{time.time():.3f}", args.signer, targets[target_i], "continuous",
                          names[idx], f"{conf:.4f}", stable, f"{ms:.1f}",
                          f"{np.mean(kp_ms_hist):.1f}", f"{fps:.1f}", len(buffer)])

    # ---------------- display (mirrored copy, landmarks drawn for display only)
    view = frame.copy()
    for lm, conn in [(res.pose_landmarks, mp.solutions.holistic.POSE_CONNECTIONS),
                     (res.left_hand_landmarks, mp.solutions.holistic.HAND_CONNECTIONS),
                     (res.right_hand_landmarks, mp.solutions.holistic.HAND_CONNECTIONS)]:
        if lm is not None:
            draw.draw_landmarks(view, lm, conn)
    view = cv2.flip(view, 1)

    lines = [
        f"Target: {targets[target_i] or '-'}   Signer: {args.signer}",
        f"{'REC ' + str(len(segment)) + ' frames' if recording else 'SPACE to record'}"
        f"   continuous: {'on' if continuous else 'off'}",
        f"Prediction: {shown[0] or '-'}   confidence {100 * shown[1]:.1f}%",
        f"FPS {fps:.1f}   MediaPipe {np.mean(kp_ms_hist):.0f} ms/frame   model {shown[2]:.1f} ms",
    ]
    for i, txt in enumerate(lines):
        cv2.putText(view, txt, (20, 40 + 35 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 255) if (i == 1 and recording) else (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imshow("ISL keypoint model", view)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == ord(" "):
        if not recording:
            segment, recording = [], True
        else:
            recording = False
            if len(segment) >= 8:
                idx, conf, ms = classify(segment)
                shown = (names[idx], conf, ms)
                log.writerow([f"{time.time():.3f}", args.signer, targets[target_i], "segment",
                              names[idx], f"{conf:.4f}", names[idx], f"{ms:.1f}",
                              f"{np.mean(kp_ms_hist):.1f}", f"{fps:.1f}", len(segment)])
                print(f"[{targets[target_i] or '-'}] -> {names[idx]}  ({100 * conf:.1f}%)")
            else:
                print("Segment too short, record again")
        log_f.flush()

    if key == ord("n"):
        target_i = (target_i + 1) % len(targets)
    if key == ord("p"):
        target_i = (target_i - 1) % len(targets)
    if key == ord("c"):
        continuous = not continuous
        history.clear()

log_f.close()
cap.release()
cv2.destroyAllWindows()
holistic.close()
print("Saved", log_path)
