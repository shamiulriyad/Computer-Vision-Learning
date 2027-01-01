"""Draw the Day-9 figures into Day-9/images/.

    python make_figures.py

Creates:
    images/tiny_cnn.png       one forward pass and one backward pass with every number
    images/slope.png          derivative, gradient descent and three learning rates
    images/learn_filter.png   a random filter becomes the Sobel edge filter
    images/training.png       digits learned by hand-written backprop, and vanishing gradients

Needs numpy, matplotlib, pillow and results.json (made by backprop_experiment.py).
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

import tiny_cnn
from backprop_experiment import load_gray, windows

HERE = Path(__file__).resolve().parent
OUT = HERE / "images"
OUT.mkdir(exist_ok=True)
SURFACE, INK, INK_2, INK_3, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BLUE, ORANGE, AMBER = "#2a78d6", "#eb6834", "#e59400"
POS, NEG = np.array([49, 87, 213]) / 255, np.array([214, 52, 52]) / 255
results = json.loads((HERE / "results.json").read_text())


def save(fig, name):
    fig.savefig(OUT / name, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("wrote images/" + name)


def text(v):
    """0.366 -> 0.37, 1.5 -> 1.5, -1.0 -> −1"""
    short = f"{v:g}" if abs(v - round(v, 1)) < 1e-6 else f"{v:.2f}"
    return ("0" if abs(v) < 0.004 else short).replace("-", "−")


def matrix(ax, values, x, y, title, biggest, size=9, frames=()):
    """Draw a matrix with its top-left corner at (x, y). Blue = positive, red = negative."""
    values = np.atleast_2d(values)
    for (r, c), v in np.ndenumerate(values):
        ink = POS if v > 0 else NEG
        ax.add_patch(Rectangle((x + c, y + r), 1, 1, fc=(*ink, 0.5 * min(1, abs(v) / biggest)), ec=INK_3, lw=0.7))
        ax.text(x + c + 0.5, y + r + 0.5, text(v), ha="center", va="center", size=size, color=INK if abs(v) > 0.004 else INK_3)
    for r, c, h, w in frames:
        ax.add_patch(Rectangle((x + c, y + r), w, h, fill=False, ec=AMBER, lw=2.6, zorder=4))
    ax.text(x + values.shape[1] / 2, y - 0.25, title, ha="center", va="bottom", size=11, weight="bold", color=INK, linespacing=1.3)


def arrow(ax, a, b, colour):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, lw=1.8, color=colour))


# -------------------------------------------------------------------- 1. the whole tiny CNN
p = tiny_cnn.start()
s = tiny_cnn.forward(p)
d = tiny_cnn.backward(p, s)
fig, ax = plt.subplots(figsize=(15.5, 7.6))
top, low = 0, 8.1
ax.text(0, top - 2.1, "FORWARD  →  make a prediction", size=14, weight="bold", color=BLUE)
ax.text(0, low - 2.1, "←  BACKWARD  how much does each number change the loss?", size=14, weight="bold", color=ORANGE)
pools = [(0, 0, 2, 2), (0, 2, 2, 2), (2, 0, 2, 2), (2, 2, 2, 2)]
col = {"X": 0, "K": 6.6, "Z": 10.2, "A": 15.8, "P": 21.4, "w": 25, "out": 28}
matrix(ax, tiny_cnn.X, col["X"], top, "image X", 6)
matrix(ax, p["K"], col["K"], top + 1, "filter K", 2)
ax.text(col["K"] + 1, top + 3.6, f"bias b = {text(p['b'])}", ha="center", size=10.5)
matrix(ax, s["Z"], col["Z"], top, "convolution Z", 3)
matrix(ax, s["A"], col["A"], top, "ReLU A", 3, frames=pools)
matrix(ax, s["P"], col["P"], top + 1, "max pool P", 3)
matrix(ax, p["w"][:, None], col["w"], top, "weights w", 2)
ax.text(col["w"] + 0.5, top + 4.6, f"bias c = {text(p['c'])}", ha="center", size=10.5)
ax.text(col["out"], top + 2, f"z = {text(s['z'])}\n\nprobability\np = {s['prob']:.3f}\n\nright answer y = 1\nloss L = {s['loss']:.3f}",
        size=12, va="center", linespacing=1.35)
for a, b in ((5.15, 6.45), (8.75, 10.05), (14.35, 15.65), (19.95, 21.25), (23.55, 24.85), (26.15, 27.8)):
    arrow(ax, (a, top + 2), (b, top + 2), BLUE)
    if a > 6:
        arrow(ax, (b, low + 2), (a, low + 2), ORANGE)
ax.text(col["X"], low + 2, "Every gradient has\nthe same shape as the\nthing it belongs to.\n\nUpdate:\nnew = old\n − 0.1 · gradient", size=11.5, va="center", color=INK_2, linespacing=1.35)
matrix(ax, d["K"], col["K"], low + 1, "∂L/∂K", 1.5)
ax.text(col["K"] + 1, low + 3.6, f"∂L/∂b = {text(d['b'])}", ha="center", size=10.5)
matrix(ax, d["Z"], col["Z"], low, "∂L/∂Z", 1.5)
matrix(ax, d["A"], col["A"], low, "∂L/∂A", 1.5, frames=pools)
matrix(ax, d["P"], col["P"], low + 1, "∂L/∂P", 1.5)
matrix(ax, d["w"][:, None], col["w"], low, "∂L/∂w", 1.5)
ax.text(col["w"] + 0.5, low + 4.6, f"∂L/∂c = {text(d['c'])}", ha="center", size=10.5)
ax.text(col["out"], low + 2, f"∂L/∂z = p − y\n= {s['prob']:.3f} − 1\n= {text(d['z'])}", size=12, va="center", linespacing=1.35)
ax.text(col["Z"] + 2, low + 4.5, "lower left: ReLU was\nclosed, 0.73 is stopped", ha="center", va="top", size=10.5, color=INK_2)
ax.text(col["A"] + 2, low + 4.5, "only the winner of each\nwindow gets it", ha="center", va="top", size=10.5, color=INK_2)
ax.set(xlim=(-0.3, 33.2), ylim=(low + 6, top - 2.8))
ax.set_aspect("equal")
ax.axis("off")
save(fig, "tiny_cnn.png")

# -------------------------------------------------------------------- 2. slope and learning rate
fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.1), sharey=True, gridspec_kw={"width_ratios": [1.25, 1, 1, 1], "wspace": 0.12})
w = np.linspace(0.6, 5.4, 200)


def loss(v):
    return (3 * v - 9) ** 2


for ax in axes:
    ax.plot(w, loss(w), color=INK_3, lw=2)
    ax.set(xlim=(0.7, 5.3), ylim=(-2, 30), xlabel="weight w")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
axes[0].set_ylabel("loss L = (3w − 9)²")
axes[0].set_title("The derivative is the slope", loc="left", size=12, weight="bold")
t = np.array([1.45, 2.55])
axes[0].plot(t, 9 - 18 * (t - 2), color=ORANGE, lw=2.5)
axes[0].plot(2, 9, "o", ms=10, color=BLUE, mec=SURFACE, mew=2)
axes[0].annotate("at w = 2 the slope is −18:\nmore w, less loss", (2, 9), (2.35, 16), size=10.5, color=INK, arrowprops={"arrowstyle": "-", "color": INK_3})
axes[0].annotate("lowest loss\nat w = 3", (3, 0), (3.95, 1.2), size=10.5, color=INK_2, arrowprops={"arrowstyle": "-", "color": INK_3})
for ax, lr, title in zip(axes[1:], (0.01, 0.05, 0.12), ("0.01: slow", "0.05: good", "0.12: too big")):
    path = [2.0]
    for _ in range(5):
        path.append(path[-1] - lr * 6 * (3 * path[-1] - 9))
    path = np.array(path)
    ax.plot(path, loss(path), "-", color=ORANGE, lw=1.3)
    ax.plot(path, loss(path), "o", ms=8, color=BLUE, mec=SURFACE, mew=1.5)
    ax.set_title("Rate " + title, loc="left", size=12, weight="bold")
    ax.annotate("start", (2, 9), (1.15, 6.5), size=10.5, color=INK_2)
save(fig, "slope.png")

# -------------------------------------------------------------------- 3. a filter learns
photo = load_gray((240, 160))
patches = windows(photo, (3, 3))
learned = results["learn_filter"]
fig = plt.figure(figsize=(15.5, 5.1))
for k, (step, K) in enumerate(zip(learned["steps"], learned["kernels"])):
    K = np.array(K)
    ax = fig.add_axes((0.25 * k + 0.055, 0.63, 0.14, 0.33))
    matrix(ax, K, 0, 0, "start: random" if step == 0 else f"after {step:,} steps", 2, size=10)
    ax.set(xlim=(-0.1, 3.1), ylim=(3.1, -0.6))
    ax.set_aspect("equal")
    ax.axis("off")
    ax = fig.add_axes((0.25 * k + 0.005, 0, 0.24, 0.58))
    ax.imshow(np.abs((patches * K).sum(axis=(2, 3))), cmap="gray", vmin=0, vmax=1.6)
    ax.axis("off")
save(fig, "learn_filter.png")

# -------------------------------------------------------------------- 4. digits, and vanishing gradients
fig, (a, b) = plt.subplots(1, 2, figsize=(15.5, 4.6), gridspec_kw={"wspace": 0.22})
scores = 100 * np.array([r["test"] for r in results["mnist"]])
epochs = np.arange(scores.shape[1])
for run in scores:
    a.plot(epochs, run, color=BLUE, lw=1, alpha=0.35)
a.plot(epochs, scores.mean(0), "o-", color=BLUE, lw=2.5, ms=8, mec=SURFACE, mew=1.5)
a.annotate(f"{scores[:, 0].mean():.1f} %\nbefore training", (0, scores[:, 0].mean()), (0.28, 8), size=11, va="center")
a.annotate(f"{scores[:, -1].mean():.1f} %", (5, scores[:, -1].mean()), (5, 99), size=11, ha="center", weight="bold")
a.set(xlabel="times through the 5,000 training digits", ylabel="10,000 new digits, % right", ylim=(0, 106), xlim=(-0.2, 5.3))
a.set_title("Digits learned with hand-written backprop (5 runs)", loc="left", size=12, weight="bold")
layers = np.arange(1, 10)
for kind, colour, name, place in (("sigmoid", ORANGE, "sigmoid", (4.6, 1.2e-6)), ("relu", BLUE, "ReLU", (4.6, 6e-3))):
    b.semilogy(layers, np.mean(results["vanishing"][kind], axis=0), "o-", color=colour, lw=2.5, ms=8, mec=SURFACE, mew=1.5)
    b.text(*place, name, size=12, weight="bold", color=INK)
b.set(xlabel="layer (1 = next to the image, 9 = output)", ylabel="mean size of ∂L/∂W", xticks=layers, ylim=(1e-8, 1e-1))
b.set_title("Gradient in each layer of a deep network", loc="left", size=12, weight="bold")
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
save(fig, "training.png")
