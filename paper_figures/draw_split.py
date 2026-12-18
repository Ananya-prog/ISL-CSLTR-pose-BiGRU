import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

TEXT, SUB = "#191919", "#3d3d3d"
VC = ["#257de0", "#f47230", "#00a884", "#8e5bd6", "#c99a06", "#d1458f"]   # V1..V6
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 300})

fig = plt.figure(figsize=(3.45, 4.15))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 120); ax.axis("off")
arr = dict(arrowstyle="-|>", color=SUB, lw=0.8, mutation_scale=6)
S, G = 4.3, 4.8                      # square size, square pitch


def sq(x, y, v, dup=False):
    ax.add_patch(Rectangle((x, y), S, S, fc=VC[v], ec="#191919" if dup else "white", lw=1.0 if dup else 0.6))
    ax.text(x + S / 2, y + S / 2, str(v + 1), ha="center", va="center", fontsize=4.6, color="white", weight="bold")


def video(x, y, v, w=10):
    ax.add_patch(Rectangle((x, y), w, 4.6, fc=VC[v], ec="none"))
    ax.text(x + w / 2, y + 2.3, f"V{v + 1}", ha="center", va="center", fontsize=5.6, color="white", weight="bold")


def panel(y, h, label):
    ax.add_patch(FancyBboxPatch((1, y), 98, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc="#f6f8fb", ec="#b8c2cc", lw=0.7))
    ax.text(2.5, y + h - 2.6, label, fontsize=7, color=TEXT, va="top", weight="bold")


def label(x, y, s, **k):
    ax.text(x, y, s, fontsize=6.1, color=SUB, va="top", **k)


# ---------------------------------------------------------------- (a)
panel(60, 58, "(a) Clip-level protocol (reconstructed)")
label(3, 109.5, "videos of\none sentence")
for i in range(3): video(3, 90 - i * 7, i)
ax.annotate("", xy=(20.5, 85), xytext=(14, 85), arrowprops=arr)
label(21.5, 109.5, "overlapping\n16-frame clips")
for i in range(3):
    for j in range(3): sq(21.5 + j * G, 90 - i * 7, i)
ax.annotate("", xy=(41, 85), xytext=(36.5, 85), arrowprops=arr)
label(41.5, 109.5, "oversampled\n(repeated rows)")
for i in range(3):
    for j in range(4): sq(41.5 + j * G, 90 - i * 7, i)
ax.annotate("", xy=(64.5, 85), xytext=(61, 85), arrowprops=arr)
label(65, 109.5, "random split of\nrows (80/10/10)")
ax.text(65, 102.2, "train", fontsize=6.1, color=TEXT, va="top")
for j, v in enumerate([0, 1, 2, 0, 1, 2, 0, 1, 2]):
    sq(65 + (j % 6) * G, 95 - (j // 6) * 5.1, v)
ax.text(65, 87.6, "validation", fontsize=6.1, color=TEXT, va="top")
for j, v in enumerate([1, 2]): sq(65 + j * G, 80.6, v, dup=True)
ax.text(65, 77.9, "test", fontsize=6.1, color=TEXT, va="top")
for j, v in enumerate([0, 2]): sq(65 + j * G, 70.8, v, dup=True)
ax.text(78.5, 74.6, "outlined: same\nclip as a\ntraining row", fontsize=5.2, color=SUB, va="top")
ax.text(3, 64.6, "93.5% of test rows are copies of training rows → 99.64% of test videos correct",
        fontsize=5.9, color="#b03024")

# ---------------------------------------------------------------- (b)
panel(2, 54, "(b) Video-disjoint protocol (this study)")
label(3, 48, "videos of\none sentence")
for i in range(6): video(3, 36.5 - i * 5.4, i, w=9)
ax.annotate("", xy=(20, 23), xytext=(13.5, 23), arrowprops=arr)
label(21, 48, "whole videos assigned before any\nsampling (one split shown)")
rows = [("train", [0, 1, 2, 3]), ("validation", [4]), ("test", [5])]
for k, (lab, vs) in enumerate(rows):
    yy = 32 - k * 8
    ax.text(21, yy + 3.6, lab, fontsize=6.1, color=TEXT, va="top")
    for j, v in enumerate(vs): video(37 + j * 11, yy, v)
label(37, 14.2, "one prediction per unseen video;\nheld-out videos rotate over five splits")
ax.text(3, 5.4, "No frame of a test video is used in training → 43.75% (BiGRU)", fontsize=5.9, color="#1e7b3a")

fig.savefig("fig_split.png"); plt.close(fig)
