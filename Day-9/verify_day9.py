"""Check every number in Day-9/README.md and learning.txt.

    python verify_day9.py

Needs only NumPy (no TensorFlow). Each check prints PASS or FAIL and the script exits with
code 1 if anything fails, so it can run as a test.
"""
import json
import sys
from pathlib import Path

import numpy as np

import tiny_cnn as net

HERE = Path(__file__).resolve().parent
README = (HERE / "README.md").read_text(encoding="utf-8")
NOTES = (HERE / "learning.txt").read_text(encoding="utf-8")
failures = 0


def check(name, got, expected, places=3):
    """Numbers must agree when rounded to `places` decimals."""
    global failures
    if isinstance(expected, (bool, str)):
        ok = got == expected
    else:
        got, expected = np.round(np.asarray(got, float), places), np.asarray(expected, float)
        ok = got.shape == expected.shape and np.allclose(got, expected, atol=1e-9)
        got, expected = got.tolist(), expected.tolist()
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {got}" + ("" if ok else f", expected {expected}"))
    failures += not ok


def written(name, *texts, notes=True):
    """These texts must be in the README (and in learning.txt)."""
    for t in texts:
        check(f"README has '{t}' ({name})", t in README, True)
        if notes:
            check(f"learning.txt has '{t}' ({name})", t in NOTES, True)


def sigmoid(v):
    return 1 / (1 + np.exp(-v))


print("\n== 1. Slope, chain rule, gradient descent: L = (3w - 9)^2 ==")
def loss(w): return (3 * w - 9) ** 2
def slope(w): return 2 * (3 * w - 9) * 3
check("loss at w = 2", loss(2), 9)
check("slope = -6 * 3", slope(2), -18)
check("loss at 2.01", loss(2.01), 8.8209, 4)
check("change of the loss", loss(2.01) - loss(2), -0.1791, 4)
check("one step with 0.05", 2 - 0.05 * slope(2), 2.9)
check("loss after it", loss(2.9), 0.09)
w = 2 - 0.12 * slope(2)
check("0.12 makes the loss grow", bool(loss(w) > loss(2)), True)
check("... and grow again", bool(loss(w - 0.12 * slope(w)) > loss(w)), True)

print("\n== 2. The small ANN ==")
x, W, v, c = np.array([1, 2.0]), np.array([[1, 0.5], [-1, 0.25]]), np.array([0.5, 1]), -0.5
z1 = W @ x
h = np.maximum(z1, 0)
z = v @ h + c
p = sigmoid(z)
check("hidden z", z1, [2, -0.5])
check("z, p, loss", [z, p, -np.log(p)], [0.5, 0.622, 0.474])
check("dL/dz", p - 1, -0.378)
check("output weights", (p - 1) * h, [-0.755, 0])
check("back to h1, h2", (p - 1) * v, [-0.189, -0.378])
check("weights of h1 and h2", np.outer((p - 1) * v * (z1 > 0), x), [[-0.189, -0.378], [0, 0]])

print("\n== 3. The tiny CNN, forward ==")
n = net.start()
s, K = net.forward(n), n["K"]
d = net.backward(n, s)
check("numbers to learn", sum(np.size(a) for a in n.values()), 10)
check("Z[0,0] by hand", 1 * 0.5 + 0 * 1 + 2 * -1 + 2 * -0.5 - 0.5, -3)
check("Z[0,0] in the network", s["Z"][0, 0], -3)
check("pooled", s["f"], [2, 1.5, 0, 2.5])
check("z by hand", 2 * -1 + 1.5 * -0.5 + 0 * -1 + 2.5 * 0.5 + 0.5, -1)
check("z, p, loss", [s["z"], s["prob"], s["loss"]], [-1, 0.269, 1.313])

print("\n== 4. The tiny CNN, backward ==")
check("dL/dp, dp/dz", [-1 / s["prob"], s["prob"] * (1 - s["prob"])], [-3.718, 0.197])
check("their product is p - y", -1 / s["prob"] * s["prob"] * (1 - s["prob"]), s["prob"] - 1, 12)
check("dL/dz", d["z"], -0.731)
check("dL/dw", d["w"], [-1.462, -1.097, 0, -1.828])
check("dL/dP", d["P"], [[0.731, 0.366], [0.731, -0.366]])
check("dL/dZ, places with a gradient", np.argwhere(d["Z"]), [[0, 2], [1, 0], [2, 3]])
check("dL/dZ, values", d["Z"][d["Z"] != 0], [0.366, 0.731, -0.366])
check("lower left window was negative", bool((s["Z"][2:, :2] < 0).all()), True)
check("pixels under the top-left weight", [net.X[0, 2], net.X[1, 0], net.X[2, 3]], [2, 2, 2])
check("dL/dK", d["K"], [[1.462, 1.462], [0.366, 0.731]])
check("dL/db, dL/dc", [d["b"], d["c"]], [0.731, -0.731])
full = np.pad(d["Z"], 1)
turned = np.array([[(full[i:i + 2, j:j + 2] * K[::-1, ::-1]).sum() for j in range(5)] for i in range(5)])
check("dL/dX = turned filter over dL/dZ with full padding", bool(np.allclose(turned, d["X"])), True)

print("\n== 5. The update ==")
after = net.update(n, d)
check("K", after["K"], [[0.354, 0.854], [-1.037, -0.573]])
check("b, c", [after["b"], after["c"]], [-0.573, 0.573])
check("w", after["w"], [-0.854, -0.390, -1, 0.683])
for steps, prob, value in ((1, 0.607, 0.500), (2, 0.692, 0.369), (10, 0.842, 0.172)):
    end = net.forward(net.train(steps)[0])
    check(f"p and loss after {steps} steps", [end["prob"], end["loss"]], [prob, value])

print("\n== 6. Gradient check ==")
def nudged(name, index, size):
    q = net.start()
    q[name] = np.array(q[name], float)
    q[name][index] += size
    return net.forward(q)["loss"]
check("loss before and after +0.01", [s["loss"], nudged("K", (0, 0), 0.01)], [1.3133, 1.3279], 4)
check("slope with 0.01", (nudged("K", (0, 0), 0.01) - s["loss"]) / 0.01, 1.47, 2)
check("slope with 0.00001", (nudged("K", (0, 0), 1e-5) - s["loss"]) / 1e-5, 1.4621, 4)
worst = max(abs((nudged(k, i, 1e-6) - nudged(k, i, -1e-6)) / 2e-6 - np.asarray(d[k])[i])
            for k in n for i in np.ndindex(np.shape(n[k])))
check("all 10 gradients agree with nudging", bool(worst < 1e-8), True)
weights = (3 * 3 * 8 + 8) + (13 * 13 * 8 * 10 + 10)
check("weights of the digit CNN", weights, 13610)
written("cost of nudging", f"{weights:,}", f"{2 * weights:,}")

print("\n== 7. The experiments: README and notes = results.json ==")
data = json.loads((HERE / "results.json").read_text())
learned = data["learn_filter"]
check("steps", learned["steps"], [0, 10, 100, 3000])
check("learned filter = Sobel", np.abs(np.array(learned["kernels"][-1]) - [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).max(), 0, 2)
check("digit CNN passed its gradient check", bool(data["gradient_check"] < 1e-7), True)
scores = 100 * np.array([r["test"] for r in data["mnist"]])
check("runs, epochs", scores.shape, [5, 6])
m = [f"{v:.1f} %" for v in scores.mean(0)]
row = "| " + " | ".join(m[:-1]) + f" | **{m[-1]}** |"
check(f"README row {row}", row in README, True)
written("first and last score", m[0], m[-1])
written("range", f"between {scores[:, -1].min():.1f} % and {scores[:, -1].max():.1f} %", notes=False)
size = {k: np.mean(r, axis=0) for k, r in data["vanishing"].items()}
check("largest slope of sigmoid", sigmoid(0) * (1 - sigmoid(0)), 0.25)
written("sigmoid, layer 8 / layer 1", f"{round(size['sigmoid'][7] / size['sigmoid'][0], -3):,.0f} times smaller")
check("ReLU, layer 8 / layer 1 is about 1", size["relu"][7] / size["relu"][0], 1, 0)

print()
if failures:
    print(f"{failures} check(s) FAILED")
    sys.exit(1)
print("All checks passed.")
