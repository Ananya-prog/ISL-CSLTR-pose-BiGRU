"""
Drawing code for the live ISL dashboard (pure OpenCV + Pillow + NumPy).
Kept separate from the camera loop so the layout can be previewed without a webcam.

Every value shown is measured by live_dashboard.py; nothing is smoothed upwards or invented.
"""

import os
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1600, 900
CAM_X, CAM_Y, CAM_W, CAM_H = 24, 84, 1040, 585            # 16:9 camera area
PANEL_X = CAM_X + CAM_W + 24
PANEL_W = W - PANEL_X - 24

# colours (BGR for OpenCV, RGB for Pillow)
BG = (24, 20, 17)
CARD = (40, 34, 29)
CARD_EDGE = (66, 58, 51)
ACCENT = (240, 160, 60)            # BGR blue-ish accent
REC = (60, 60, 235)
OK = (120, 200, 80)
MISS = (90, 90, 110)
POSE_C = (235, 200, 90)
LEFT_C = (60, 150, 245)
RIGHT_C = (130, 215, 90)


def _rgb(bgr):
    return (bgr[2], bgr[1], bgr[0])


TXT = (236, 238, 240)              # RGB
SUBTXT = (150, 158, 168)
ACC_RGB = _rgb(ACCENT)


def _font(size, bold=False):
    names = (["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold
             else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"])
    dirs = ["C:/Windows/Fonts", "/usr/share/fonts/truetype/dejavu", "/Library/Fonts", ""]
    for n in names:
        for d in dirs:
            path = os.path.join(d, n) if d else n
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


F = {k: _font(*v) for k, v in {
    "title": (26, True), "h": (17, True), "big": (30, True), "body": (17, False),
    "small": (14, False), "smallb": (14, True), "mono": (15, False), "chip": (15, True)}.items()}


# ------------------------------------------------------------------ primitives
def rounded(img, x, y, w, h, r, color, alpha=1.0, edge=None):
    overlay = img if alpha >= 1 else img.copy()
    cv2.rectangle(overlay, (x + r, y), (x + w - r, y + h), color, -1, cv2.LINE_AA)
    cv2.rectangle(overlay, (x, y + r), (x + w, y + h - r), color, -1, cv2.LINE_AA)
    for cx, cy in ((x + r, y + r), (x + w - r, y + r), (x + r, y + h - r), (x + w - r, y + h - r)):
        cv2.circle(overlay, (cx, cy), r, color, -1, cv2.LINE_AA)
    if alpha < 1:
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    if edge is not None:
        for (a, b) in (((x + r, y), (x + w - r, y)), ((x + r, y + h), (x + w - r, y + h)),
                       ((x, y + r), (x, y + h - r)), ((x + w, y + r), (x + w, y + h - r))):
            cv2.line(img, a, b, edge, 1, cv2.LINE_AA)
        for (cx, cy, ang) in ((x + r, y + r, 180), (x + w - r, y + r, 270),
                              (x + w - r, y + h - r, 0), (x + r, y + h - r, 90)):
            cv2.ellipse(img, (cx, cy), (r, r), ang, 0, 90, edge, 1, cv2.LINE_AA)


def card(img, x, y, w, h):
    rounded(img, x, y, w, h, 12, CARD, edge=CARD_EDGE)


def fit(draw, text, font, max_w):
    if draw.textlength(text, font=font) <= max_w:
        return text
    while text and draw.textlength(text + "…", font=font) > max_w:
        text = text[:-1]
    return text + "…"


def wrap(draw, text, font, max_w, max_lines=2):
    words, lines, cur = text.split(), [], ""
    for wd in words:
        t = (cur + " " + wd).strip()
        if draw.textlength(t, font=font) <= max_w:
            cur = t
        else:
            lines.append(cur)
            cur = wd
    lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = fit(draw, lines[-1] + " …", font, max_w)
    return lines


# ------------------------------------------------------------------ camera view
def draw_skeleton(view, pts, conns, color, radius=3, thick=2):
    """pts: list of (x, y) in pixels or None; conns: list of (i, j)."""
    for i, j in conns:
        if i < len(pts) and j < len(pts) and pts[i] is not None and pts[j] is not None:
            cv2.line(view, pts[i], pts[j], color, thick, cv2.LINE_AA)
    for q in pts:
        if q is not None:
            cv2.circle(view, q, radius + 1, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(view, q, radius, color, -1, cv2.LINE_AA)


def corner_brackets(img, x, y, w, h, color, L=34, t=3):
    for (px, py, dx, dy) in ((x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
        cv2.line(img, (px, py), (px + dx * L, py), color, t, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * L), color, t, cv2.LINE_AA)


def place_camera(canvas, frame):
    """Letterbox the (already mirrored, landmark-drawn) frame into the camera area."""
    h, w = frame.shape[:2]
    s = min(CAM_W / w, CAM_H / h)
    nw, nh = int(w * s), int(h * s)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    rounded(canvas, CAM_X - 2, CAM_Y - 2, CAM_W + 4, CAM_H + 4, 14, (10, 10, 10))
    ox, oy = CAM_X + (CAM_W - nw) // 2, CAM_Y + (CAM_H - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return ox, oy, nw, nh


# ------------------------------------------------------------------ full frame
def render(frame, st):
    """
    frame : BGR camera image, mirrored, landmarks already drawn
    st    : dict with the measured state (see live_dashboard.py)
    returns the 1600 x 900 BGR dashboard image
    """
    c = np.zeros((H, W, 3), np.uint8)
    c[:] = BG
    # header band
    cv2.rectangle(c, (0, 0), (W, 64), (30, 26, 22), -1)
    cv2.line(c, (0, 64), (W, 64), CARD_EDGE, 1)

    ox, oy, nw, nh = place_camera(c, frame)
    rec = st["recording"]
    corner_brackets(c, ox + 10, oy + 10, nw - 20, nh - 20, REC if rec else ACCENT)

    # segment progress bar under the camera
    bar_y = CAM_Y + CAM_H + 18
    card(c, CAM_X, bar_y, CAM_W, 70)
    n_seg = st["segment_frames"]
    frac = min(1.0, n_seg / max(1, st["n_steps"]))
    rounded(c, CAM_X + 20, bar_y + 40, CAM_W - 40, 12, 6, (60, 52, 46))
    if frac > 0:
        rounded(c, CAM_X + 20, bar_y + 40, max(12, int((CAM_W - 40) * frac)), 12, 6, REC if rec else ACCENT)

    # motion sparkline (wrist speed, measured)
    sp_y = bar_y + 70 + 14
    card(c, CAM_X, sp_y, CAM_W, H - sp_y - 52)
    motion = np.asarray(st["motion"], np.float32)
    gx, gy, gw, gh = CAM_X + 20, sp_y + 34, CAM_W - 40, H - sp_y - 52 - 46
    if len(motion) > 1 and gh > 10:
        m = motion / max(1e-6, float(np.percentile(motion, 98)) or 1.0)
        m = np.clip(m, 0, 1)
        xs = np.linspace(gx, gx + gw, len(m)).astype(int)
        ys = (gy + gh - m * gh).astype(int)
        poly = np.array([[gx, gy + gh]] + list(zip(xs, ys)) + [[gx + gw, gy + gh]], np.int32)
        ov = c.copy()
        cv2.fillPoly(ov, [poly], ACCENT, cv2.LINE_AA)
        cv2.addWeighted(ov, 0.25, c, 0.75, 0, c)
        cv2.polylines(c, [np.array(list(zip(xs, ys)), np.int32)], False, ACCENT, 2, cv2.LINE_AA)

    # right panel cards
    px, pw = PANEL_X, PANEL_W
    y_pred, h_pred = 84, 150
    y_top3, h_top3 = y_pred + h_pred + 16, 190
    y_perf, h_perf = y_top3 + h_top3 + 16, 132
    y_lm, h_lm = y_perf + h_perf + 16, 74
    y_hist = y_lm + h_lm + 16
    h_hist = H - y_hist - 52
    for y, h in ((y_pred, h_pred), (y_top3, h_top3), (y_perf, h_perf), (y_lm, h_lm), (y_hist, h_hist)):
        card(c, px, y, pw, h)

    # top-3 bars
    top = st["top3"]
    for k, (name, p) in enumerate(top):
        by = y_top3 + 52 + k * 44
        rounded(c, px + 20, by + 22, pw - 40, 10, 5, (60, 52, 46))
        if p > 0:
            rounded(c, px + 20, by + 22, max(10, int((pw - 40) * p)), 10, 5, ACCENT if k == 0 else (150, 120, 90))

    # landmark status dots
    for k, (lab, okk) in enumerate((("Pose", st["pose_ok"]), ("Left hand", st["left_ok"]),
                                    ("Right hand", st["right_ok"]))):
        cx = px + 30 + k * (pw - 40) // 3
        cv2.circle(c, (cx, y_lm + 48), 7, OK if okk else MISS, -1, cv2.LINE_AA)

    # REC chip background
    chip_w = 190
    rounded(c, W - chip_w - 24, 16, chip_w, 32, 16, REC if rec else (70, 62, 55))
    if rec and int(time.time() * 2) % 2 == 0:
        cv2.circle(c, (W - chip_w - 24 + 22, 32), 7, (255, 255, 255), -1, cv2.LINE_AA)

    # ------------------------------------------------ text pass (Pillow)
    im = Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    d.text((24, 16), "ISL Sentence Recognition", font=F["title"], fill=TXT)
    tw = d.textlength("ISL Sentence Recognition", font=F["title"])
    d.text((24 + tw + 18, 24), "Live demonstration  ·  keypoints + BiGRU  ·  282,466 parameters  ·  97 sentences",
           font=F["small"], fill=SUBTXT)
    chip = f"REC  {n_seg} frames" if rec else ("CONTINUOUS" if st["continuous"] else "READY")
    d.text((W - chip_w - 24 + (44 if rec else 0) + (0 if rec else (chip_w - d.textlength(chip, font=F["chip"])) / 2), 22),
           chip, font=F["chip"], fill=(255, 255, 255))

    # camera labels
    d.text((CAM_X + 20, bar_y + 12), "Sentence segment", font=F["h"], fill=TXT)
    seg_txt = (f"{n_seg} frames captured  ·  resampled to {st['n_steps']} steps" if n_seg
               else "Press SPACE to start and stop a sentence")
    d.text((CAM_X + CAM_W - 20 - d.textlength(seg_txt, font=F["small"]), bar_y + 15), seg_txt,
           font=F["small"], fill=SUBTXT)
    d.text((CAM_X + 20, sp_y + 10), "Hand motion (wrist speed, last 4 s)", font=F["h"], fill=TXT)
    if st.get("target"):
        tgt = fit(d, "Target: " + st["target"], F["smallb"], 520)
        d.text((CAM_X + CAM_W - 20 - d.textlength(tgt, font=F["smallb"]), sp_y + 12), tgt,
               font=F["smallb"], fill=ACC_RGB)

    # prediction card
    d.text((px + 20, y_pred + 14), "PREDICTED SENTENCE", font=F["smallb"], fill=SUBTXT)
    pred = st["prediction"] or "—"
    for k, line in enumerate(wrap(d, pred, F["big"], pw - 40, 2)):
        d.text((px + 20, y_pred + 40 + k * 38), line, font=F["big"], fill=TXT)
    conf_txt = (f"softmax {100 * st['confidence']:.1f}%  (uncalibrated)" if st["prediction"]
                else "no sentence classified yet")
    d.text((px + 20, y_pred + h_pred - 30), conf_txt, font=F["small"], fill=SUBTXT)

    # top-3 card
    d.text((px + 20, y_top3 + 14), "TOP-3 CANDIDATES", font=F["smallb"], fill=SUBTXT)
    if not top:
        d.text((px + 20, y_top3 + 60), "Candidates appear after the first sentence", font=F["body"], fill=SUBTXT)
    for k, (name, p) in enumerate(top):
        by = y_top3 + 52 + k * 44
        d.text((px + 20, by), fit(d, f"{k + 1}. {name}", F["body"], pw - 120), font=F["body"],
               fill=TXT if k == 0 else SUBTXT)
        pt = f"{100 * p:.1f}%"
        d.text((px + pw - 20 - d.textlength(pt, font=F["mono"]), by + 1), pt, font=F["mono"], fill=TXT)

    # performance card (all measured)
    d.text((px + 20, y_perf + 14), "MEASURED PERFORMANCE", font=F["smallb"], fill=SUBTXT)
    rows = [("Camera loop", f"{st['fps']:.1f} fps"),
            ("MediaPipe Holistic", f"{st['kp_ms']:.1f} ms / frame"),
            ("BiGRU classifier", f"{st['model_ms']:.2f} ms" if st["model_ms"] else "—"),
            ("Device", st["device"])]
    for k, (a, b) in enumerate(rows):
        yy = y_perf + 40 + k * 22
        d.text((px + 20, yy), a, font=F["small"], fill=SUBTXT)
        d.text((px + pw - 20 - d.textlength(b, font=F["mono"]), yy), b, font=F["mono"], fill=TXT)

    # landmarks card
    d.text((px + 20, y_lm + 12), "LANDMARKS DETECTED", font=F["smallb"], fill=SUBTXT)
    for k, lab in enumerate(("Pose", "Left hand", "Right hand")):
        cx = px + 30 + k * (pw - 40) // 3
        d.text((cx + 14, y_lm + 38), lab, font=F["small"], fill=TXT)

    # history card
    d.text((px + 20, y_hist + 14), "RECENT SENTENCES", font=F["smallb"], fill=SUBTXT)
    if not st["history"]:
        d.text((px + 20, y_hist + 44), "None yet", font=F["small"], fill=SUBTXT)
    for k, (tstr, name, p) in enumerate(list(st["history"])[::-1][: max(1, (h_hist - 44) // 26)]):
        yy = y_hist + 42 + k * 26
        d.text((px + 20, yy), tstr, font=F["mono"], fill=SUBTXT)
        d.text((px + 100, yy), fit(d, name, F["small"], pw - 190), font=F["small"], fill=TXT)
        pt = f"{100 * p:.0f}%"
        d.text((px + pw - 20 - d.textlength(pt, font=F["mono"]), yy), pt, font=F["mono"], fill=SUBTXT)

    # footer
    keys = "SPACE  record / stop      C  continuous mode      N / P  target sentence      S  screenshot      Q  quit"
    d.text((24, H - 36), keys, font=F["small"], fill=SUBTXT)
    note = "Confidence is the raw softmax output; not evaluated with native signers."
    d.text((W - 24 - d.textlength(note, font=F["small"]), H - 36), note, font=F["small"], fill=SUBTXT)

    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
