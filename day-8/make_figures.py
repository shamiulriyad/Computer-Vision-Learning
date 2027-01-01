"""Draw the Day-8 figures into day-8/images/.

    python make_figures.py

Creates:
    images/all_types.png      one photo, every kind of augmentation
    images/pixel_moves.png    the same operations on a 5x5 grid, so each pixel can be followed
    images/fill_modes.png     four ways to fill the empty corners after a rotation
    images/label_changes.png  when augmentation breaks the label
    images/results.png        what each type did in our experiment (needs results.json)

Also writes lab_data/results.js for augmentation_lab.html.
Only needs numpy, matplotlib and pillow.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image, ImageEnhance

HERE = Path(__file__).resolve().parent
OUT = HERE / "images"
OUT.mkdir(exist_ok=True)
SURFACE, INK, INK_2, INK_3, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"

W, H = 480, 320
photo = Image.open(HERE.parent / "Day-2" / "data" / "images.jpg").convert("RGB").resize((W, H), Image.LANCZOS)


def save(fig, name):
    fig.savefig(OUT / name, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("wrote images/" + name)


# --------------------------------------------------------------------------
# The geometry: one 2x2 matrix + a shift, measured from the image centre
# --------------------------------------------------------------------------
def rotation(deg):
    """Counter-clockwise on the screen (y points down, as in every image)."""
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def warp(img, m, shift=(0, 0), fill="constant"):
    """Every OUTPUT pixel asks: which input pixel do I come from? (inverse mapping)"""
    a = np.asarray(img, dtype=float)
    h, w = a.shape[:2]
    cx, cy = (w - 1) / 2, (h - 1) / 2
    y, x = np.mgrid[:h, :w]
    inv = np.linalg.inv(np.asarray(m, dtype=float))
    dx, dy = x - cx - shift[0], y - cy - shift[1]
    sx = inv[0, 0] * dx + inv[0, 1] * dy + cx
    sy = inv[1, 0] * dx + inv[1, 1] * dy + cy
    if fill == "reflect":                       # ... c b a | a b c | c b a ...
        sx = w - 0.5 - np.abs((sx + 0.5) % (2 * w) - w)
        sy = h - 0.5 - np.abs((sy + 0.5) % (2 * h) - h)
    elif fill == "wrap":
        sx, sy = (sx + 0.5) % w - 0.5, (sy + 0.5) % h - 0.5
    inside = (sx > -0.5) & (sx < w - 0.5) & (sy > -0.5) & (sy < h - 0.5)
    sx, sy = np.clip(sx, 0, w - 1), np.clip(sy, 0, h - 1)
    x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
    out = (a[y0, x0] * (1 - fx) + a[y0, x1] * fx) * (1 - fy) + (a[y1, x0] * (1 - fx) + a[y1, x1] * fx) * fy
    if fill == "constant":
        out[~inside] = 0
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))


def scale(sx, sy=None):
    return np.diag([sx, sx if sy is None else sy])


# --------------------------------------------------------------------------
# 1. Every type on one photo
# --------------------------------------------------------------------------
def figure_all_types():
    rng = np.random.default_rng(8)
    noisy = np.clip(np.asarray(photo) + rng.normal(0, 30, (H, W, 3)), 0, 255).astype(np.uint8)
    erased = np.array(photo)
    erased[150:250, 190:300] = 127
    hsv = np.array(photo.convert("HSV"))
    hsv[..., 0] = (hsv[..., 0].astype(int) + 140) % 256
    groups = [
        ("Mirror and turn", [
            (photo, "Original"),
            (photo.transpose(Image.Transpose.FLIP_LEFT_RIGHT), "Horizontal flip"),
            (photo.transpose(Image.Transpose.FLIP_TOP_BOTTOM), "Vertical flip"),
            (warp(photo, rotation(20)), "Rotation +20°")]),
        ("Size and place", [
            (warp(photo, scale(1.5)), "Zoom in ×1.5"),
            (warp(photo, scale(0.7)), "Zoom out ×0.7"),
            (photo.crop((30, 90, 330, 290)).resize((W, H), Image.LANCZOS), "Crop, then resize"),
            (warp(photo, np.eye(2), (90, 40)), "Translation (+90, +40)")]),
        ("Change the shape", [
            (warp(photo, scale(1.5, 1)), "Stretch width ×1.5"),
            (warp(photo, scale(1, 1.5)), "Stretch height ×1.5"),
            (warp(photo, [[1, 0.35], [0, 1]]), "Shear 0.35"),
            (warp(photo, rotation(12) @ scale(1.25, 1.1), (-25, 10)), "Several together")]),
        ("Change the pixels", [
            (ImageEnhance.Brightness(photo).enhance(1.5), "Brightness ×1.5"),
            (Image.merge("HSV", [Image.fromarray(hsv[..., i]) for i in range(3)]).convert("RGB"), "Colour (hue)"),
            (Image.fromarray(noisy), "Noise"),
            (Image.fromarray(erased), "Random erasing")]),
    ]
    fig, axes = plt.subplots(4, 4, figsize=(13.5, 10.6), facecolor=SURFACE)
    for row, (group, panels) in zip(axes, groups):
        for ax, (im, title) in zip(row, panels):
            ax.imshow(im)
            ax.set_title(title, fontsize=12, color=INK, fontweight="bold" if title == "Original" else "normal")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(ORANGE if title == "Original" else GRID)
                s.set_linewidth(3 if title == "Original" else 1)
        row[0].set_ylabel(group, fontsize=12, color=INK_2, labelpad=8)
    fig.suptitle("One photo, 15 new training images. The label is always “car”.",
                 fontsize=16, fontweight="bold", color=INK, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    save(fig, "all_types.png")


# --------------------------------------------------------------------------
# 2. Follow the pixels
# --------------------------------------------------------------------------
F = np.array([[0, 1, 2, 3, 0],
              [0, 4, 0, 0, 0],
              [0, 5, 6, 0, 0],
              [0, 7, 0, 0, 0],
              [0, 8, 0, 0, 0]])


def shift_grid(x, tx, ty):
    """Move right by tx and down by ty; empty cells become 0."""
    out = np.zeros_like(x)
    h, w = x.shape
    out[max(ty, 0):h + min(ty, 0), max(tx, 0):w + min(tx, 0)] = \
        x[max(-ty, 0):h + min(-ty, 0), max(-tx, 0):w + min(-tx, 0)]
    return out


def figure_pixel_moves():
    panels = [
        (F, "Original", "the letter F"),
        (F[:, ::-1], "Horizontal flip", "x′ = 4 − x"),
        (F[::-1], "Vertical flip", "y′ = 4 − y"),
        (np.rot90(F), "Rotation +90°", "x′ = y,  y′ = 4 − x"),
        (shift_grid(F, 1, 1), "Translation (1, 1)", "x′ = x + 1,  y′ = y + 1"),
        (F[0:3, 1:4], "Crop 3×3", "img[0:3, 1:4]"),
    ]
    fig, axes = plt.subplots(1, 6, figsize=(16, 3.5), facecolor=SURFACE)
    for ax, (g, title, rule) in zip(axes, panels):
        n = len(g)
        o = (5 - n) / 2
        for r in range(n):
            for c in range(n):
                v = g[r, c]
                ax.add_patch(Rectangle((c + o, r + o), 1, 1, facecolor="#bcd6f5" if v else "white",
                                       edgecolor=GRID, lw=1))
                ax.text(c + o + 0.5, r + o + 0.5, str(v), ha="center", va="center", fontsize=13,
                        color=INK if v else INK_3, fontweight="bold" if v else "normal")
        ax.add_patch(Rectangle((o, o), n, n, fill=False, edgecolor=INK_2, lw=1.8))
        ax.set_xlim(-0.1, 5.1), ax.set_ylim(5.1, -0.1)
        ax.set_aspect("equal"), ax.axis("off")
        ax.set_title(title, fontsize=13, fontweight="bold", color=INK)
        ax.text(2.5, 5.45, rule, ha="center", va="center", fontsize=11, color=INK_2)
    fig.tight_layout()
    save(fig, "pixel_moves.png")


# --------------------------------------------------------------------------
# 3. Filling the empty corners
# --------------------------------------------------------------------------
def figure_fill_modes():
    notes = {"constant": "one colour, here black", "nearest": "repeat the edge pixel",
             "reflect": "mirror the photo (Keras default)", "wrap": "continue from the other side"}
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.2), facecolor=SURFACE)
    for ax, (mode, note) in zip(axes, notes.items()):
        ax.imshow(warp(photo, rotation(20) @ scale(0.8), fill=mode))
        ax.set_title(mode, fontsize=13, fontweight="bold", color=INK)
        ax.set_xlabel(note, fontsize=11, color=INK_2)
        ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout()
    save(fig, "fill_modes.png")


# --------------------------------------------------------------------------
# 4. When the label changes
# --------------------------------------------------------------------------
def glyph(text):
    """A character drawn big and black on white, as an array."""
    fig = plt.figure(figsize=(2, 2), dpi=100)
    fig.text(0.5, 0.5, text, ha="center", va="center", fontsize=100, family="DejaVu Sans", fontweight="bold")
    fig.canvas.draw()
    a = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    ink = np.argwhere(a.min(axis=2) < 128)                 # put the ink exactly in the middle
    (t, l), (b, r) = ink.min(axis=0), ink.max(axis=0) + 1
    out = np.full((200, 200, 3), 255, dtype=np.uint8)
    y, x = (200 - (b - t)) // 2, (200 - (r - l)) // 2
    out[y:y + b - t, x:x + r - l] = a[t:b, l:r]
    return out


def figure_label_changes():
    cases = [("6", lambda a: a[::-1, ::-1], "Rotation 180°", "6 becomes 9"),
             ("b", lambda a: a[:, ::-1], "Horizontal flip", "b becomes d"),
             ("b", lambda a: a[::-1], "Vertical flip", "b becomes p"),
             ("→", lambda a: a[:, ::-1], "Horizontal flip", "right becomes left")]
    fig, axes = plt.subplots(1, 8, figsize=(15, 2.7), facecolor=SURFACE,
                             gridspec_kw={"wspace": 0.08})
    for k, (ch, f, op, what) in enumerate(cases):
        a = glyph(ch)
        left, right = axes[2 * k], axes[2 * k + 1]
        left.imshow(a), right.imshow(f(a))
        left.set_title("before", fontsize=11, color=INK_2)
        right.set_title(op, fontsize=11, color=INK_2)
        right.set_xlabel(what, fontsize=12, fontweight="bold", color=INK)
        for ax, col in ((left, GRID), (right, ORANGE)):
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(col), s.set_linewidth(2)
    save(fig, "label_changes.png")


# --------------------------------------------------------------------------
# 5. The experiment
# --------------------------------------------------------------------------
NAMES = {"none": "No augmentation", "horizontal_flip": "Horizontal flip", "vertical_flip": "Vertical flip",
         "rotation_15": "Rotation ±15°", "rotation_180": "Rotation ±180°", "zoom": "Zoom ±15 %",
         "crop": "Pad 3, crop 28×28", "translation": "Translation ±10 %", "stretch": "Stretch ±15 %",
         "shear": "Shear ±0.2", "combined": "Rotate + shift + stretch"}


def write_lab_data():
    """The same scores as a small JS file for augmentation_lab.html."""
    data = json.loads((HERE / "results.json").read_text())
    rows = []
    for t, name in NAMES.items():
        mine = [r for r in data["runs"] if r["type"] == t]
        test = [100 * r["test"] for r in mine]
        rows.append({"type": t, "name": name, "test": round(float(np.mean(test)), 4),
                     "min": round(min(test), 2), "max": round(max(test), 2),
                     "moved": round(100 * float(np.mean([r["moved"] for r in mine])), 4)})
    out = {"train_images": data["train_images"], "steps": data["steps"], "seeds": len(data["seeds"]), "rows": rows}
    (HERE / "lab_data").mkdir(exist_ok=True)
    (HERE / "lab_data" / "results.js").write_text(
        "// Made by make_figures.py from results.json\nwindow.RESULTS = " + json.dumps(out, ensure_ascii=False) + ";\n",
        encoding="utf-8")
    print("wrote lab_data/results.js")


def figure_results():
    data = json.loads((HERE / "results.json").read_text())
    runs = data["runs"]
    mean = {t: {k: 100 * np.mean([r[k] for r in runs if r["type"] == t]) for k in ("test", "moved")} for t in NAMES}
    spread = {t: [100 * r["test"] for r in runs if r["type"] == t] for t in NAMES}
    order = sorted(NAMES, key=lambda t: mean[t]["test"])

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), facecolor=SURFACE, gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axes[0]
    for i, t in enumerate(order):
        a, b = mean[t]["test"], mean[t]["moved"]
        ax.plot([min(spread[t]), max(spread[t])], [i, i], color=BLUE, lw=6, alpha=0.22, solid_capstyle="round")
        ax.plot(a, i, "o", ms=10, color=BLUE, mec=SURFACE, mew=2)
        ax.plot(b, i, "D", ms=9, color=ORANGE, mec=SURFACE, mew=2)
        ax.text(101, i, f"{a:.1f}", va="center", ha="right", fontsize=11, color=INK)
        ax.text(105.5, i, f"{b:.1f}", va="center", ha="right", fontsize=11, color=INK)
    base = mean["none"]["test"]
    ax.axvline(base, color=INK_3, lw=1.2, ls=(0, (4, 4)), zorder=0)
    ax.set_yticks(range(len(order)), [NAMES[t] for t in order], fontsize=11.5, color=INK)
    for lab, t in zip(ax.get_yticklabels(), order):
        lab.set_fontweight("bold" if t in ("none", "combined") else "normal")
    low = min(min(m.values()) for m in mean.values())
    ax.set_xlim(np.floor(low / 5) * 5 - 1, 106)
    ax.set_xticks(np.arange(np.floor(low / 5) * 5, 96, 5))
    ax.set_xlabel("correct answers (%), mean of 5 runs; the pale bar is the lowest to highest run", color=INK_2)
    ax.grid(axis="x", color=GRID, lw=0.8), ax.set_axisbelow(True)
    top = len(order) - 0.25
    ax.plot([], [], "o", ms=9, color=BLUE, label="normal test images")
    ax.plot([], [], "D", ms=8, color=ORANGE, label="moved and turned test images")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=2, frameon=False, fontsize=11, labelcolor=INK_2)
    ax.text(101, top, "normal", ha="right", fontsize=9.5, color=INK_2)
    ax.text(105.5, top, "moved", ha="right", fontsize=9.5, color=INK_2)
    ax.set_ylim(-0.6, len(order) + 0.1)

    ax = axes[1]
    steps = np.arange(1, 21) * data["steps"] // 20
    for t, col, name in (("none", ORANGE, "no augmentation"), ("combined", BLUE, "rotate + shift + stretch")):
        loss = np.mean([r["val_loss"] for r in runs if r["type"] == t], axis=0)
        ax.plot(steps, loss, color=col, lw=2)
        ax.plot(steps[-1], loss[-1], "o", ms=8, color=col, mec=SURFACE, mew=2)
        ax.annotate(f"{name}: {loss[-1]:.2f}", (steps[-1], loss[-1]), xytext=(0, 10 if t == "none" else -22),
                    textcoords="offset points", ha="right", fontsize=11, color=INK)
    ax.set_ylim(0, None)
    ax.set_xlabel("training step", color=INK_2), ax.set_ylabel("loss on 2,000 test images (lower is better)", color=INK_2)
    ax.set_title("The test loss while training", fontsize=12.5, fontweight="bold", color=INK, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8), ax.set_axisbelow(True)
    for ax in axes:
        ax.tick_params(colors=INK_2, length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    for lab in axes[0].get_yticklabels():
        lab.set_color(INK)
    fig.suptitle("Same CNN, same 200 digits. Only the augmentation changes.", fontsize=15, fontweight="bold",
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "results.png")


if __name__ == "__main__":
    figure_all_types()
    figure_pixel_moves()
    figure_fill_modes()
    figure_label_changes()
    if (HERE / "results.json").exists():
        figure_results()
        write_lab_data()
    else:
        print("no results.json yet: run augmentation_experiment.py first")
