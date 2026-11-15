"""Draw the Day-6 figures into Day-6/images/.

    python make_figures.py

Creates:
    images/pooling_types.png         one 4x4 input, four kinds of pooling
    images/lenet5_architecture.png   LeNet-5 (redrawn after Fig. 2 of LeCun et al., 1998)
    images/alexnet_architecture.png  AlexNet (single-stream version, 227x227 input)

Only needs numpy and matplotlib.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

OUT = Path(__file__).resolve().parent / "images"
OUT.mkdir(exist_ok=True)

# Colours: one per layer TYPE (fixed order, used the same way in every figure).
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_3 = "#8a8984"
GRID = "#d6d5d0"
C_INPUT = "#8a8984"   # input image
C_CONV = "#2a78d6"    # convolution
C_POOL = "#eb6834"    # pooling / subsampling
C_FC = "#1baf7a"      # fully connected


def tint(hex_color, amount):
    """Mix a colour with white. amount=0 -> colour, amount=1 -> white."""
    rgb = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(rgb + (1 - rgb) * amount)


# --------------------------------------------------------------------------
# 1. Pooling types
# --------------------------------------------------------------------------
X = np.array([[1, 3, 2, 1],
              [4, 6, 5, 0],
              [3, 1, 1, 2],
              [0, 2, 4, 8]])


def pool(x, mode):
    out = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            win = x[2 * i:2 * i + 2, 2 * j:2 * j + 2]
            out[i, j] = win.max() if mode == "max" else win.mean()
    return out


# Each 2x2 window gets its own light tint so you can follow it to the output.
WINDOW_TINTS = [tint(C_CONV, 0.80), tint(C_POOL, 0.80),
                tint(C_FC, 0.80), tint("#eda100", 0.78)]


def draw_grid(ax, values, x0, y0, cell, title, subtitle="", window_colors=None,
              bold_mask=None, fmt="{:g}", fontsize=15):
    rows, cols = values.shape
    for r in range(rows):
        for c in range(cols):
            if window_colors is not None:
                fc = window_colors[(r // 2) * 2 + (c // 2)] if rows == 4 else window_colors[r * 2 + c]
            else:
                fc = "white"
            ax.add_patch(Rectangle((x0 + c * cell, y0 - (r + 1) * cell), cell, cell,
                                   facecolor=fc, edgecolor=GRID, lw=1))
            bold = bold_mask is not None and bold_mask[r, c]
            ax.text(x0 + (c + 0.5) * cell, y0 - (r + 0.5) * cell, fmt.format(values[r, c]),
                    ha="center", va="center", fontsize=fontsize,
                    color=INK if bold or bold_mask is None else INK_3,
                    fontweight="bold" if bold else "normal")
    # thick lines between the 2x2 windows on the 4x4 input
    if rows == 4:
        ax.plot([x0 + 2 * cell] * 2, [y0, y0 - 4 * cell], color=INK_2, lw=2)
        ax.plot([x0, x0 + 4 * cell], [y0 - 2 * cell] * 2, color=INK_2, lw=2)
    ax.add_patch(Rectangle((x0, y0 - rows * cell), cols * cell, rows * cell,
                           fill=False, edgecolor=INK_2, lw=2))
    ax.text(x0 + cols * cell / 2, y0 + 0.55, title, ha="center", va="bottom",
            fontsize=13, fontweight="bold", color=INK)
    if subtitle:
        ax.text(x0 + cols * cell / 2, y0 + 0.18, subtitle, ha="center", va="bottom",
                fontsize=10, color=INK_2)


def figure_pooling():
    fig, ax = plt.subplots(figsize=(15, 4.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    cell = 0.9
    top = 3.6

    # input, with the max of each window in bold
    bold = np.zeros_like(X, dtype=bool)
    for i in range(2):
        for j in range(2):
            win = X[2 * i:2 * i + 2, 2 * j:2 * j + 2]
            r, c = np.unravel_index(win.argmax(), win.shape)
            bold[2 * i + r, 2 * j + c] = True
    draw_grid(ax, X, 0, top, cell, "Input 4×4", "one channel of a feature map",
              WINDOW_TINTS, bold)

    mx, av = pool(X, "max"), pool(X, "avg")
    draw_grid(ax, mx, 5.2, top - cell, cell, "Max pooling", "2×2, stride 2 → 2×2",
              WINDOW_TINTS)
    draw_grid(ax, av, 8.2, top - cell, cell, "Average pooling", "2×2, stride 2 → 2×2",
              WINDOW_TINTS, fmt="{:g}")
    draw_grid(ax, np.array([[X.max()]]), 11.6, top - 1.5 * cell, cell,
              "Global max", "whole map → 1×1")
    draw_grid(ax, np.array([[X.mean()]]), 14.6, top - 1.5 * cell, cell,
              "Global average", "whole map → 1×1", fmt="{:.4f}", fontsize=11)

    arrow = dict(arrowstyle="-|>", mutation_scale=18, color=INK_2, lw=1.6)
    ax.add_patch(FancyArrowPatch((3.85, top - 2 * cell), (5.0, top - 2 * cell), **arrow))

    ax.text(0, -0.55, "Bold = the value max pooling keeps from each coloured 2×2 window. "
            "Average of the whole map = 43 / 16 = 2.6875.",
            fontsize=10.5, color=INK_2, ha="left")
    ax.set_xlim(-0.3, 16.2)
    ax.set_ylim(-0.9, 4.7)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(OUT / "pooling_types.png", dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------
# 2. Architecture diagrams (feature maps drawn as 3-D slabs)
# --------------------------------------------------------------------------
def slab(ax, x, h, depth, color, n_sheets=1):
    """A stack of feature maps: front face h x h, pushed back by `depth`."""
    dx, dy = 0.45 * depth, 0.30 * depth
    y = -h / 2
    light, mid = tint(color, 0.55), tint(color, 0.30)
    # side and top faces
    ax.add_patch(Polygon([(x + h * 0.0 + 0, y + h), (x + dx, y + h + dy),
                          (x + dx + h * 0.32, y + h + dy), (x + h * 0.32, y + h)],
                         closed=True, facecolor=light, edgecolor=color, lw=1))
    ax.add_patch(Polygon([(x + h * 0.32, y), (x + h * 0.32 + dx, y + dy),
                          (x + h * 0.32 + dx, y + h + dy), (x + h * 0.32, y + h)],
                         closed=True, facecolor=mid, edgecolor=color, lw=1))
    # sheets behind the front face hint at "many channels"
    for k in range(n_sheets - 1, 0, -1):
        f = k / n_sheets
        ax.add_patch(Rectangle((x + dx * f, y + dy * f), h * 0.32, h,
                               facecolor=tint(color, 0.70), edgecolor=color, lw=0.6))
    ax.add_patch(Rectangle((x, y), h * 0.32, h, facecolor=tint(color, 0.15),
                           edgecolor=color, lw=1.2))
    return x + h * 0.32 + dx  # right edge


def vector(ax, x, h, color):
    ax.add_patch(Rectangle((x, -h / 2), 0.22, h, facecolor=tint(color, 0.15),
                           edgecolor=color, lw=1.2))
    return x + 0.22


def draw_architecture(layers, ops, filename, title, subtitle, xgap=1.15, fig_w=16, fig_h=5.4,
                      note=None):
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    x = 0.0
    lefts, rights, tops = [], [], []
    for kind, h, depth, sheets, top_label, bottom_label in layers:
        color = {"input": C_INPUT, "conv": C_CONV, "pool": C_POOL, "fc": C_FC}[kind]
        lefts.append(x)
        if kind == "fc":
            right = vector(ax, x, h, color)
            top_y = h / 2
        else:
            right = slab(ax, x, h, depth, color, sheets)
            top_y = h / 2 + 0.30 * depth
        rights.append(right)
        tops.append(top_y)
        cx = (x + right) / 2
        ax.text(cx, top_y + 0.22, top_label, ha="center", va="bottom", fontsize=11,
                fontweight="bold", color=INK)
        ax.text(cx, -h / 2 - 0.22, bottom_label, ha="center", va="top", fontsize=9.5,
                color=INK_2, linespacing=1.35)
        x = right + xgap

    arrow = dict(arrowstyle="-|>", mutation_scale=14, color=INK_3, lw=1.3)
    for i, op in enumerate(ops):
        x0, x1 = rights[i] + 0.08, lefts[i + 1] - 0.08
        ax.add_patch(FancyArrowPatch((x0, 0), (x1, 0), **arrow))
        ax.text((x0 + x1) / 2, 0.14, op, ha="center", va="bottom", fontsize=8.6,
                color=INK_2, linespacing=1.25)

    ymax = max(tops) + 1.75
    ymin = -max(l[1] for l in layers) / 2 - 1.5
    ax.text(0, ymax + 0.35, title, fontsize=16, fontweight="bold", color=INK, ha="left")
    ax.text(0, ymax - 0.05, subtitle, fontsize=10.5, color=INK_2, ha="left")

    # legend: layer type -> colour (identity never by colour alone: every block is also labelled)
    lx, yy = 0.0, ymax - 0.55
    for name, col in [("Input", C_INPUT), ("Convolution", C_CONV),
                      ("Pooling / subsampling", C_POOL), ("Fully connected", C_FC)]:
        ax.add_patch(Rectangle((lx, yy - 0.11), 0.22, 0.22, facecolor=tint(col, 0.15),
                               edgecolor=col, lw=1.2))
        ax.text(lx + 0.35, yy, name, va="center", fontsize=9.5, color=INK_2)
        lx += 0.35 + 0.115 * len(name) + 0.6

    if note:
        ax.text(0, ymin + 0.2, note, fontsize=9.2, color=INK_2, ha="left", va="top")
        ymin -= 0.5
    ax.set_xlim(-0.4, x - xgap + 0.4)
    ax.set_ylim(ymin, ymax + 0.8)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(OUT / filename, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def figure_lenet():
    # (kind, height, depth, sheets, top label, bottom label)
    layers = [
        ("input", 3.2, 0.0, 1, "INPUT", "32×32×1"),
        ("conv", 2.8, 0.9, 6, "C1", "6 @ 28×28\n156 params"),
        ("pool", 1.4, 0.9, 6, "S2", "6 @ 14×14\n12 params*"),
        ("conv", 1.0, 1.6, 16, "C3", "16 @ 10×10\n1,516 params*"),
        ("pool", 0.5, 1.6, 16, "S4", "16 @ 5×5\n32 params*"),
        ("fc", 3.0, 0, 1, "C5", "120\n48,120"),
        ("fc", 2.1, 0, 1, "F6", "84\n10,164"),
        ("fc", 1.0, 0, 1, "OUTPUT", "10\n840"),
    ]
    ops = ["conv 5×5\n6 filters", "subsample\n2×2, s=2", "conv 5×5\n16 filters",
           "subsample\n2×2, s=2", "conv 5×5\n120 filters", "full\nconnection",
           "Gaussian\nconnection"]
    draw_architecture(
        layers, ops, "lenet5_architecture.png",
        "LeNet-5 (LeCun, Bottou, Bengio & Haffner, 1998)",
        "Redrawn after Fig. 2 of “Gradient-Based Learning Applied to Document "
        "Recognition”.  ≈ 60,000 trainable parameters.",
        xgap=1.45, fig_w=16, fig_h=5.6,
        note="* Paper values. In S2/S4 each map has 1 trainable coefficient + 1 bias; "
             "C3 connects each map to only some S2 maps. The modern Keras version (no "
             "weights in pooling, C3 fully connected) has 61,706 parameters.")


def figure_alexnet():
    layers = [
        ("input", 3.4, 0.0, 1, "Input", "227×227×3"),
        ("conv", 2.2, 1.0, 6, "Conv1", "55×55×96\n34,944"),
        ("pool", 1.5, 1.0, 6, "Pool1", "27×27×96\n0"),
        ("conv", 1.5, 1.8, 8, "Conv2", "27×27×256\n614,656"),
        ("pool", 0.95, 1.8, 8, "Pool2", "13×13×256\n0"),
        ("conv", 0.95, 2.4, 9, "Conv3", "13×13×384\n885,120"),
        ("conv", 0.95, 2.4, 9, "Conv4", "13×13×384\n1,327,488"),
        ("conv", 0.95, 1.8, 8, "Conv5", "13×13×256\n884,992"),
        ("pool", 0.5, 1.8, 8, "Pool3", "6×6×256\n0"),
        ("fc", 3.4, 0, 1, "FC6", "4096\n37,752,832"),
        ("fc", 3.4, 0, 1, "FC7", "4096\n16,781,312"),
        ("fc", 2.2, 0, 1, "FC8", "1000\n4,097,000"),
    ]
    ops = ["conv 11×11\n96, s=4", "LRN +\nmax 3×3\ns=2", "conv 5×5\n256, p=2",
           "LRN +\nmax 3×3\ns=2", "conv 3×3\n384, p=1", "conv 3×3\n384, p=1",
           "conv 3×3\n256, p=1", "max 3×3\ns=2", "flatten\n9,216", "dropout\n0.5",
           "dropout\n0.5"]
    draw_architecture(
        layers, ops, "alexnet_architecture.png",
        "AlexNet (Krizhevsky, Sutskever & Hinton, 2012)",
        "Single-stream version of the two-GPU network.  62.4 M parameters "
        "(≈ 61 M with the paper’s two-GPU split); 58.6 M of them are in FC6–FC8.",
        xgap=1.35, fig_w=19, fig_h=5.8,
        note="Every conv and FC layer except FC8 is followed by ReLU; FC8 ends in a 1000-way softmax. "
             "Numbers under each block: output shape, then trainable parameters.")


if __name__ == "__main__":
    figure_pooling()
    figure_lenet()
    figure_alexnet()
    for p in sorted(OUT.glob("*.png")):
        print("wrote", p.relative_to(OUT.parent))
