"""Make the homepage pictures: one photo, shown the way each lesson looks at it.

    python assets/make_images.py

Needs numpy and pillow. Writes assets/journey/day2.jpg ... day9.jpg and assets/photo.js
(the photo as text, so the live filter also works when index.html is opened from disk).
"""
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "journey"
OUT.mkdir(exist_ok=True)
W, H = 720, 480
BOARD, CHALK, AMBER = np.array([15, 51, 38]), np.array([244, 247, 239]), (255, 184, 28)

photo = Image.open(ROOT / "Day-2" / "data" / "images.jpg").convert("RGB").resize((W, H), Image.LANCZOS)
gray = np.array(photo.convert("L")).astype(float)


def font(size):
    for name in ("consolab.ttf", "DejaVuSansMono-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def save(im, day):
    im.convert("RGB").save(OUT / f"day{day}.jpg", quality=84, optimize=True)


def chalk(values):
    """0 -> board green, 1 -> chalk white."""
    v = np.clip(values, 0, 1)[..., None]
    return Image.fromarray((BOARD * (1 - v) + CHALK * v).astype(np.uint8))


def cells(im, draw, values, box, cell, size, zero_ring=False):
    """Draw a small matrix as grey cells with their numbers."""
    x0, y0 = box
    rows, cols = values.shape
    for r in range(rows):
        for c in range(cols):
            v = int(values[r, c])
            ring = zero_ring and (r in (0, rows - 1) or c in (0, cols - 1))
            xy = [x0 + c * cell, y0 + r * cell, x0 + (c + 1) * cell - 2, y0 + (r + 1) * cell - 2]
            fill = tuple(BOARD) if ring else (v, v, v)
            draw.rectangle(xy, fill=fill, outline=(96, 140, 118) if ring else None)
            ink = (150, 190, 170) if ring else (20, 20, 20) if v > 120 else (240, 240, 240)
            draw.text(((xy[0] + xy[2]) / 2, (xy[1] + xy[3]) / 2), str(v), fill=ink, font=font(size), anchor="mm")


# Day 2: OpenCV. Draw a rectangle and a label, as cv2.rectangle and cv2.putText do.
im = photo.copy()
d = ImageDraw.Draw(im)
d.rectangle([48, 158, 676, 398], outline=AMBER, width=5)
d.rectangle([48, 122, 214, 160], fill=AMBER)
d.text((60, 141), "sports car", fill=(20, 30, 24), font=font(24), anchor="lm")
save(im, 2)

# Day 3: edges found with the two Sobel filters.
p = np.pad(gray, 1, mode="edge")
gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
save(chalk(np.hypot(gx, gy) / 420), 3)

# Day 4: real pixel values around the front wheel, with the 3x3 filter window.
small = np.array(photo.convert("L").resize((90, 60), Image.LANCZOS))
im = Image.new("RGB", (W, H), tuple(BOARD))
d = ImageDraw.Draw(im)
cells(im, d, small[32:38, 50:59], (0, 0), 80, 26)
d.rectangle([160, 80, 398, 318], outline=AMBER, width=8)
save(im, 4)

# Day 5: a ring of zeros around the image.
im = Image.new("RGB", (W, H), tuple(BOARD))
d = ImageDraw.Draw(im)
cells(im, d, np.pad(small[32:36, 51:58], 1), (0, 0), 80, 26, zero_ring=True)
d.rectangle([3, 3, 238, 238], outline=AMBER, width=8)
save(im, 5)

# Day 6: max pooling, stronger from left to right.
rgb = np.array(photo)
im = rgb.copy()
for k, f in enumerate((1, 8, 16, 40)):
    blocks = rgb.reshape(H // f, f, W // f, f, 3).max(axis=(1, 3))
    big = blocks.repeat(f, 0).repeat(f, 1)
    im[:, k * 180:(k + 1) * 180] = big[:, k * 180:(k + 1) * 180]
im = Image.fromarray(im)
d = ImageDraw.Draw(im)
for k in (1, 2, 3):
    d.line([k * 180, 0, k * 180, H], fill=tuple(CHALK), width=4)
save(im, 6)

# Day 7: one feature map from each VGG16 block, then Grad-CAM.
lab = ROOT / "day-7" / "images" / "lab"
im = Image.new("RGB", (W, H), "white")
for k, name in enumerate(["block1_conv2", "block2_conv2", "block3_conv3", "block4_conv3", "block5_conv3"]):
    first = 2 if name == "block2_conv2" else 0
    tile = Image.open(lab / f"vgg16_{name}.jpg").crop((first * 134, 0, first * 134 + 128, 128))
    im.paste(tile.resize((238, 238), Image.NEAREST), ((k % 3) * 241, (k // 3) * 241))
im.paste(Image.open(lab / "vgg16_cam.jpg").resize((238, 238), Image.LANCZOS), (482, 241))
save(im, 7)

# Day 8: nine versions of the photo, the original in the middle.
def affine(a, b, c, d, tx=0, ty=0):
    """Apply [[a, b], [c, d]] around the centre, then shift. Pillow wants the way back, so invert it."""
    k = a * d - b * c
    ia, ib, ic, id_ = d / k, -b / k, -c / k, a / k
    cx, cy = W / 2, H / 2
    return photo.transform((W, H), Image.Transform.AFFINE,
                           (ia, ib, cx - ia * (cx + tx) - ib * (cy + ty), ic, id_, cy - ic * (cx + tx) - id_ * (cy + ty)),
                           Image.Resampling.BICUBIC, fillcolor=tuple(BOARD))


versions = [photo.transpose(Image.Transpose.FLIP_LEFT_RIGHT), affine(0.966, 0.259, -0.259, 0.966), affine(1.5, 0, 0, 1.5),
            photo.crop((40, 130, 490, 430)).resize((W, H), Image.LANCZOS), photo, affine(1, 0, 0, 1, 170, 60),
            affine(1, 0, 0, 1.5), affine(1, 0.35, 0, 1), photo.point(lambda v: v * 0.5)]
im = Image.new("RGB", (W, H), "white")
for k, v in enumerate(versions):
    im.paste(v.resize((238, 158), Image.LANCZOS), ((k % 3) * 241, (k // 3) * 161))
ImageDraw.Draw(im).rectangle([241, 161, 478, 318], outline=AMBER, width=5)
save(im, 8)

# Day 9: a random filter learns to find edges. Four strips: start, 10, 100 and 3,000 training steps.
kernels = json.loads((ROOT / "Day-9" / "results.json").read_text())["learn_filter"]["kernels"]
im = Image.new("RGB", (W, H))
half = np.pad(np.array(photo.convert("L").resize((W // 2, H // 2), Image.LANCZOS)) / 255, 1, mode="edge")
for k, kernel in enumerate(kernels):
    out = sum(kernel[m][n] * half[m:m + H // 2, n:n + W // 2] for m in range(3) for n in range(3))
    strip = chalk(np.abs(out) / 1.6).resize((W, H), Image.BICUBIC)
    im.paste(strip.crop((k * 180, 0, (k + 1) * 180, H)), (k * 180, 0))
d = ImageDraw.Draw(im)
for k in (1, 2, 3):
    d.line([k * 180, 0, k * 180, H], fill=AMBER, width=4)
save(im, 9)

# The live filter works on a 480 x 320 copy.
buf = io.BytesIO()
photo.resize((480, 320), Image.LANCZOS).save(buf, "JPEG", quality=82)
(HERE / "photo.js").write_text(
    f'// Made by make_images.py\nwindow.PHOTO = "data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}";\n')
print(*(f"{f.name} {f.stat().st_size // 1024} KB" for f in [*sorted(OUT.iterdir()), HERE / "photo.js"]), sep="\n")
