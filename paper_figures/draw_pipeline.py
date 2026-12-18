import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

TEXT, SUB = "#191919", "#3d3d3d"
FIX_FC, FIX_EC = "#eaf2fc", "#5b7fa8"
TRN_FC, TRN_EC = "#fde9dc", "#c2571a"
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 300})

fig = plt.figure(figsize=(6.9, 2.55))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 200); ax.set_ylim(5, 80); ax.axis("off")

W, H, GAP = 34.5, 20, 6.0
xs = [2 + k * (W + GAP) for k in range(5)]
Y1, Y2 = 50, 15

def box(x, y, title, body, kind):
    fc, ec = (TRN_FC, TRN_EC) if kind == "trained" else (FIX_FC, FIX_EC)
    ls = (0, (3, 2)) if kind == "train-only" else "-"
    lw = 1.4 if kind == "trained" else 0.9
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.3,rounding_size=1.8",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + W / 2, y + H - 3.2, title, ha="center", va="top", fontsize=6.6, color=TEXT, weight="bold")
    ax.text(x + W / 2, y + H - 7.8, body, ha="center", va="top", fontsize=5.8, color=SUB, linespacing=1.15)
    tag = {"fixed": "fixed", "trained": "trained", "train-only": "fixed, training only"}[kind]
    ax.text(x + W - 1.2, y + 1.2, tag, ha="right", va="bottom", fontsize=4.9, color=ec, style="italic")

arr = dict(arrowstyle="-|>", color=SUB, lw=0.9, mutation_scale=7)
def right(x, y): ax.annotate("", xy=(x + W + GAP - 0.6, y + H / 2), xytext=(x + W + 0.6, y + H / 2), arrowprops=arr)
def left(x, y): ax.annotate("", xy=(x - GAP + 0.6, y + H / 2), xytext=(x - 0.6, y + H / 2), arrowprops=arr)

row1 = [("1. Sentence video", "dataset frames\nor webcam", "fixed"),
        ("2. MediaPipe Holistic", "25 pose + 2 × 21\nhand landmarks (x, y)", "fixed"),
        ("3. Normalisation", "origin = shoulder centre\nscale = shoulder width", "fixed"),
        ("4. Segment sampling", "T = 32 steps over\nthe whole sentence", "fixed"),
        ("5. Augmentation", "scale, rotation, shift,\njitter (one per sample)", "train-only")]
row2 = [("6. Feature vector", "354 per step:\nposition 136, velocity 134,\nhand shape 84", "fixed"),
        ("7. Projection + BiGRU", "354 → 128, then\n2 layers × 2 × 64 units", "trained"),
        ("8. Attention pooling", "weighted sum over time\n+ residual head (→ 97)", "trained"),
        ("9. Softmax", "probabilities over\n97 sentence classes", "fixed"),
        ("10. Prediction", "test: average over 5\nsampling offsets", "fixed")]

for k, (t, b, kind) in enumerate(row1):
    box(xs[k], Y1, t, b, kind)
    if k < 4: right(xs[k], Y1)
for k, (t, b, kind) in enumerate(row2):
    x = xs[4 - k]
    box(x, Y2, t, b, kind)
    if k < 4: left(x, Y2)
ax.annotate("", xy=(xs[4] + W / 2, Y2 + H + 0.8), xytext=(xs[4] + W / 2, Y1 - 0.8), arrowprops=arr)

ax.text(2, 76.5, "Blue: fixed processing (no learned weights).  Orange: trained (282,466 parameters).  "
        "Dashed: applied during training only.", fontsize=6.0, color=TEXT, va="top")
ax.text(2, 9.5, "No RGB pixels reach the classifier; training, testing and the live application share one feature code path.",
        fontsize=5.9, color=SUB, va="top")
fig.savefig("fig_pipeline.png", bbox_inches="tight", pad_inches=0.04); plt.close(fig)
