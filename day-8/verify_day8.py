"""Check every number in day-8/README.md and learning.txt.

    python verify_day8.py

Needs only NumPy (no TensorFlow, no OpenCV). Each check prints PASS or FAIL and the script
exits with code 1 if anything fails, so it can run as a test.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
README = (HERE / "README.md").read_text(encoding="utf-8")
NOTES = (HERE / "learning.txt").read_text(encoding="utf-8")
failures = 0


def check(name, got, expected):
    global failures
    ok = np.allclose(got, expected) if isinstance(expected, (np.ndarray, float, tuple)) else got == expected
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: got {got!r}" + ("" if ok else f", expected {expected!r}"))
    failures += not ok


print("\n== 1. The 5x5 letter F ==")
F = np.array([[0, 1, 2, 3, 0], [0, 4, 0, 0, 0], [0, 5, 6, 0, 0], [0, 7, 0, 0, 0], [0, 8, 0, 0, 0]])


def moved(rule):
    """Send every pixel (x, y) to rule(x, y); pixels that leave the image are lost."""
    out = np.zeros_like(F)
    for y in range(5):
        for x in range(5):
            nx, ny = rule(x, y)
            if 0 <= nx < 5 and 0 <= ny < 5:
                out[ny, nx] = F[y, x]
    return out


check("horizontal flip: x' = 4 - x", bool((moved(lambda x, y: (4 - x, y)) == F[:, ::-1]).all()), True)
check("vertical flip: y' = 4 - y", bool((moved(lambda x, y: (x, 4 - y)) == F[::-1]).all()), True)
check("rotation +90: x' = y, y' = 4 - x", bool((moved(lambda x, y: (y, 4 - x)) == np.rot90(F)).all()), True)
check("translation (1, 1): first row is empty", moved(lambda x, y: (x + 1, y + 1))[0].tolist(), [0] * 5)
check("crop img[0:3, 1:4]", F[0:3, 1:4].tolist(), [[1, 2, 3], [4, 0, 0], [5, 6, 0]])

print("\n== 2. One pixel, (123, 190) in a 480x320 photo ==")
t = np.deg2rad(20)
R = [[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]


def send(m, shift=(0, 0)):
    centre = np.array([240, 160])
    return tuple((np.array(m) @ (np.array([123, 190]) - centre) + centre + shift).round(1).tolist())


check("horizontal flip", send([[-1, 0], [0, 1]]), (357.0, 190.0))
check("vertical flip", send([[1, 0], [0, -1]]), (123.0, 130.0))
check("rotation +20", send(R), (140.3, 228.2))
check("zoom x1.5", send([[1.5, 0], [0, 1.5]]), (64.5, 205.0))
check("stretch width x1.5", send([[1.5, 0], [0, 1]]), (64.5, 190.0))
check("shear 0.35", send([[1, 0.35], [0, 1]]), (133.5, 190.0))
check("translation (80, 30)", send(np.eye(2), (80, 30)), (203.0, 220.0))
check("cos 20, sin 20", (round(np.cos(t), 3), round(np.sin(t), 3)), (0.940, 0.342))
check("the four products of the rotation", tuple(round(v, 1) for v in
      (np.cos(t) * -117, np.sin(t) * 30, -np.sin(t) * -117, np.cos(t) * 30)), (-109.9, 10.3, 40.0, 28.2))
check("plus turns counter-clockwise: a point on the right goes up", bool((np.array(R) @ [1, 0])[1] < 0), True)
shift_first = np.array(R) @ (np.array([10, 0]) + [80, 30])
turn_first = np.array(R) @ [10, 0] + [80, 30]
check("the order of shift and rotation matters", bool(np.allclose(shift_first, turn_first)), False)

print("\n== 3. Small calculations ==")
check("x = 100 after a horizontal flip, width 480", (480 - 1) - 100, 379)
check("AlexNet crop positions, 224 from 256", (256 - 224 + 1) ** 2, 1089)
check("... with flips", 2 * (256 - 224 + 1) ** 2, 2178)
check("the paper's own count", 32 * 32 * 2, 2048)
check("RandomRotation(0.1) in degrees", 0.1 * 360, 36.0)
check("1,000 photos x 50 epochs", 1000 * 50, 50_000)
check("uint8: 250 + 10", int((np.array([250], np.uint8) + np.array([10], np.uint8))[0]), 4)
box = (32, 451)
check("box after a flip keeps its width", (480 - box[0]) - (480 - box[1]), box[1] - box[0])

print("\n== 4. The experiment: README and notes = results.json ==")
data = json.loads((HERE / "results.json").read_text())
types = list(dict.fromkeys(r["type"] for r in data["runs"]))
check("number of types", len(types), 11)
check("networks trained", len(data["runs"]), 55)
check("runs per type", sorted({sum(r["type"] == k for r in data["runs"]) for k in types}), [5])
score = {k: {m: np.array([100 * r[m] for r in data["runs"] if r["type"] == k]) for m in ("train", "test", "moved")}
         for k in types}
base = score["none"]["test"].mean()
NAMES = {"none": "No augmentation", "horizontal_flip": "Horizontal flip", "vertical_flip": "Vertical flip",
         "rotation_15": "Rotation ±15°", "rotation_180": "Rotation ±180°", "zoom": "Zoom ±15 %",
         "crop": "Pad 3, crop 28×28", "translation": "Translation ±10 %", "stretch": "Stretch ±15 %",
         "shear": "Shear ±0.2", "combined": "Rotate + shift + stretch"}


def table_row(k):
    """One line of the README table, made from the raw scores."""
    s, gain = score[k], score[k]["test"].mean() - base
    change = "" if k == "none" else f"{gain:+.1f}".replace("-", "−")
    bold = "**" if k in ("none", "combined") else ""
    return (f"| {bold}{NAMES[k]}{bold} | {s['test'].mean():.1f} % ({s['test'].min():.1f} to {s['test'].max():.1f}) "
            f"| {change} | {s['moved'].mean():.1f} % |")


if __name__ == "__main__":
    for k in types:
        check(f"README row for {k}", table_row(k) in README, True)
        in_notes = f"{score[k]['test'].mean():.1f} %" in NOTES and f"{score[k]['moved'].mean():.1f} %" in NOTES
        check(f"learning.txt scores for {k}", in_notes, True)
    print()
    if failures:
        print(f"{failures} check(s) FAILED")
        sys.exit(1)
    print("All checks passed.")
