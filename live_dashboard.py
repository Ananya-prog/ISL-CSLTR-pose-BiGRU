"""
Live desktop dashboard for the keypoint BiGRU model (used for the paper's Fig. 9 screenshot).

    python live_dashboard.py --ckpt results/kpabl2_bigru_f0/best.pth --targets targets.txt

Keys
    SPACE  start / stop one sentence (the whole segment is classified, as in training)
    C      continuous mode on/off (sliding window over the last --window kept frames)
    N / P  next / previous target sentence from --targets
    S      save a screenshot of the dashboard (results/screenshots/)
    F      full screen on/off
    Q      quit

Everything on screen is measured: the raw softmax output of the model, the camera-loop rate,
MediaPipe time per frame and model time per prediction. Nothing is boosted or smoothed upwards.
Every prediction is logged to results/live_kp_<time>.csv (same columns as webcam_predict_kp.py).
"""

import argparse
import csv
import os
import time
from collections import Counter, deque

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch

import dashboard_ui as ui
from config import CLIPS_CSV, DEVICE, RESULTS_DIR
from extract_keypoints import frame_vector
from model import ISLTransformer
from video_dataset import build_input, segment_indices

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default=os.path.join(RESULTS_DIR, "kpabl2_bigru_f0", "best.pth"))
p.add_argument("--signer", default="unknown")
p.add_argument("--targets", default=None, help="text file, one target sentence per line")
p.add_argument("--camera", type=int, default=0)
p.add_argument("--frame_skip", type=int, default=2, help="keep 1 of every N camera frames")
p.add_argument("--window", type=int, default=30, help="kept frames used in continuous mode")
p.add_argument("--min_conf", type=float, default=0.30)
p.add_argument("--fullscreen", action="store_true")
args = p.parse_args()

device = torch.device(DEVICE)
state = torch.load(args.ckpt, map_location=device, weights_only=False)
model = ISLTransformer(**state["model_config"]).to(device).eval()
model.load_state_dict(state["model_state_dict"])
N_STEPS = state.get("frames", 32)
VELOCITY = state.get("velocity", True)
HANDSHAPE = state.get("handshape", False)
dev_name = (f"GPU ({torch.cuda.get_device_name(0).replace('NVIDIA ', '').replace('GeForce ', '')})"
            if device.type == "cuda" else "CPU")

names = (pd.read_csv(CLIPS_CSV).drop_duplicates("label").sort_values("label")["sentence"]
         .astype(str).str.strip().tolist())
targets = ([l.strip() for l in open(args.targets, encoding="utf-8") if l.strip()]
           if args.targets else [""])
target_i = 0


@torch.no_grad()
def classify(seq):
    x = torch.tensor(np.stack(seq), dtype=torch.float32)
    x = x[segment_indices(len(x), N_STEPS, train=False)]
    x = build_input(x, True, VELOCITY, HANDSHAPE).unsqueeze(0).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    probs = torch.softmax(model(x).float(), 1)[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t) * 1000
    pv, pi = probs.topk(3)
    return [(names[int(i)], float(v)) for v, i in zip(pv, pi)], int(pi[0]), ms


# ---------------------------------------------------------------- logging
os.makedirs(RESULTS_DIR, exist_ok=True)
shot_dir = os.path.join(RESULTS_DIR, "screenshots")
os.makedirs(shot_dir, exist_ok=True)
log_path = os.path.join(RESULTS_DIR, time.strftime("live_kp_%Y%m%d_%H%M%S.csv"))
log_f = open(log_path, "w", newline="")
log = csv.writer(log_f)
log.writerow(["time", "signer", "target_sentence", "mode", "raw_prediction", "raw_confidence",
              "stable_prediction", "latency_ms", "keypoint_ms", "fps", "segment_frames"])

# ---------------------------------------------------------------- MediaPipe + camera
H_ = mp.solutions.holistic
holistic = H_.Holistic(static_image_mode=False, model_complexity=1,
                       min_detection_confidence=0.5, min_tracking_confidence=0.5)
POSE_CONN = [(a, b) for a, b in H_.POSE_CONNECTIONS if a < 25 and b < 25]
HAND_CONN = list(H_.HAND_CONNECTIONS)

cap = cv2.VideoCapture(args.camera)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

WIN = "ISL Sentence Recognition - live demonstration"
cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN, ui.W, ui.H)
fullscreen = args.fullscreen
if fullscreen:
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


def to_px(landmarks, w, h, keep=None):
    """MediaPipe landmarks -> mirrored pixel points (display only)."""
    if landmarks is None:
        return None
    pts = []
    for k, lm in enumerate(landmarks.landmark):
        if keep is not None and k >= keep:
            break
        pts.append((int((1.0 - lm.x) * w), int(lm.y * h)))
    return pts


buffer = deque(maxlen=args.window)
votes = deque(maxlen=5)
history = deque(maxlen=8)
motion = deque([0.0] * 60, maxlen=60)          # about 4 s of kept frames at ~15 fps
segment, recording, continuous = [], False, False
center, scale = np.array([0.5, 0.5], np.float32), 0.25
prev_vec = None
cam_count, kept, fps, fps_t, fps_n = 0, 0, 0.0, time.time(), 0
kp_ms = deque(maxlen=30)
shown = {"prediction": "", "confidence": 0.0, "top3": [], "model_ms": 0.0}
last_shot = ""

print("SPACE record | C continuous | N/P target | S screenshot | F full screen | Q quit")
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
    kp_ms.append((time.perf_counter() - t) * 1000)
    vec, center, scale = frame_vector(res, center, scale)

    # wrist speed in shoulder-normalised units (pose landmarks 15 and 16), display only
    if prev_vec is not None:
        a, b = vec[30:34].reshape(2, 2), prev_vec[30:34].reshape(2, 2)
        valid = (np.abs(a).sum(1) > 0) & (np.abs(b).sum(1) > 0)
        motion.append(float(np.linalg.norm(a - b, axis=1)[valid].mean()) if valid.any() else 0.0)
    prev_vec = vec

    cam_count += 1
    if cam_count % args.frame_skip == 0:
        buffer.append(vec)
        kept += 1
        if recording:
            segment.append(vec)
        if continuous and len(buffer) >= 16 and kept % 6 == 0:
            top3, idx, ms = classify(list(buffer))
            conf, stable = top3[0][1], ""
            if conf >= args.min_conf:
                votes.append(idx)
                c, n = Counter(votes).most_common(1)[0]
                if n >= 3:
                    stable = names[c]
                    shown = {"prediction": stable, "confidence": conf, "top3": top3, "model_ms": ms}
            log.writerow([f"{time.time():.3f}", args.signer, targets[target_i], "continuous",
                          names[idx], f"{conf:.4f}", stable, f"{ms:.2f}",
                          f"{np.mean(kp_ms):.1f}", f"{fps:.1f}", len(buffer)])

    # ---------------- camera view: mirrored, styled landmarks (display only)
    view = cv2.flip(frame, 1)
    h, w = view.shape[:2]
    pose = to_px(res.pose_landmarks, w, h, keep=25)
    left = to_px(res.left_hand_landmarks, w, h)
    right = to_px(res.right_hand_landmarks, w, h)
    if pose:
        ui.draw_skeleton(view, pose, POSE_CONN, ui.POSE_C, radius=3, thick=2)
    if left:
        ui.draw_skeleton(view, left, HAND_CONN, ui.LEFT_C, radius=2, thick=2)
    if right:
        ui.draw_skeleton(view, right, HAND_CONN, ui.RIGHT_C, radius=2, thick=2)

    st = {"recording": recording, "continuous": continuous,
          "segment_frames": len(segment) if recording or segment else 0, "n_steps": N_STEPS,
          "motion": list(motion), "fps": fps, "kp_ms": float(np.mean(kp_ms)), "device": dev_name,
          "pose_ok": res.pose_landmarks is not None, "left_ok": res.left_hand_landmarks is not None,
          "right_ok": res.right_hand_landmarks is not None, "history": history,
          "target": targets[target_i], **shown}
    dash = ui.render(view, st)
    cv2.imshow(WIN, dash)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), ord("Q"), 27):
        break
    if key == ord(" "):
        if not recording:
            segment, recording = [], True
        else:
            recording = False
            if len(segment) >= 8:
                top3, idx, ms = classify(segment)
                shown = {"prediction": names[idx], "confidence": top3[0][1], "top3": top3, "model_ms": ms}
                history.append((time.strftime("%H:%M:%S"), names[idx], top3[0][1]))
                log.writerow([f"{time.time():.3f}", args.signer, targets[target_i], "segment",
                              names[idx], f"{top3[0][1]:.4f}", names[idx], f"{ms:.2f}",
                              f"{np.mean(kp_ms):.1f}", f"{fps:.1f}", len(segment)])
                print(f"[{targets[target_i] or '-'}] -> {names[idx]}  ({100 * top3[0][1]:.1f}%)")
            else:
                print("Segment too short (fewer than 8 kept frames), record again")
            log_f.flush()
    if key in (ord("c"), ord("C")):
        continuous = not continuous
        votes.clear()
    if key in (ord("n"), ord("N")):
        target_i = (target_i + 1) % len(targets)
    if key in (ord("p"), ord("P")):
        target_i = (target_i - 1) % len(targets)
    if key in (ord("s"), ord("S")):
        last_shot = os.path.join(shot_dir, time.strftime("dashboard_%Y%m%d_%H%M%S.png"))
        cv2.imwrite(last_shot, dash)
        print("Saved screenshot", last_shot)
    if key in (ord("f"), ord("F")):
        fullscreen = not fullscreen
        cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)

log_f.close()
cap.release()
cv2.destroyAllWindows()
holistic.close()
print("Saved", log_path)
