"""Three experiments with backpropagation written by hand. No TensorFlow: only NumPy and Pillow.

    python backprop_experiment.py      # under a minute, writes results.json

1. learn_filter   one 3x3 filter starts random and learns the Sobel edge filter from a photo
2. mnist          a small CNN learns to read digits (5 runs)
3. vanishing      how big is the gradient in each layer of a deep network, sigmoid against ReLU (5 runs)
"""
import json
import os
import time
import urllib.request
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")               # several runs share the processor
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SOBEL = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
windows = np.lib.stride_tricks.sliding_window_view


def load_mnist():
    path = Path.home() / ".keras" / "datasets" / "mnist.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz", path)
    with np.load(path) as f:
        return (f["x_train"] / np.float32(255), f["y_train"].astype(int),
                f["x_test"] / np.float32(255), f["y_test"].astype(int))


# ---------------------------------------------------------------- 1. learn one filter
def load_gray(size=(120, 80)):
    photo = Image.open(HERE.parent / "Day-2" / "data" / "images.jpg").convert("L").resize(size, Image.LANCZOS)
    return np.array(photo) / 255.0


def learn_filter(steps=3000, lr=1.0, seed=1):
    """Show the network the photo and the wanted edge picture. It has to find the filter itself."""
    photo = load_gray()
    patches = windows(photo - photo.mean(), (3, 3))              # every 3x3 window of the photo
    wanted = (patches * SOBEL).sum(axis=(2, 3))
    K = np.random.default_rng(seed).normal(0, 1, (3, 3))
    kernels, losses = [K.copy()], []
    for _ in range(steps):
        error = (patches * K).sum(axis=(2, 3)) - wanted          # forward
        losses.append(float((error ** 2).mean()))
        gradient = 2 * (patches * error[..., None, None]).mean(axis=(0, 1))     # backward: input times error
        K = K - lr * gradient                                    # update
        kernels.append(K.copy())
    return kernels, losses


# ---------------------------------------------------------------- 2. a small CNN for digits
def cnn_start(rng, filters=8):
    return {"K": rng.normal(0, np.sqrt(2 / 9), (9, filters)).astype("float32"), "b": np.zeros(filters, "float32"),
            "W": rng.normal(0, np.sqrt(1 / 1352), (13 * 13 * filters, 10)).astype("float32"), "c": np.zeros(10, "float32")}


def cnn_forward(p, x):
    """x: (n, 28, 28) -> 8 filters 3x3 -> ReLU -> 2x2 max pool -> 10 classes"""
    n = len(x)
    patches = windows(x, (3, 3), axis=(1, 2)).reshape(n, 676, 9)                   # all 26x26 windows as rows
    Z = patches @ p["K"] + p["b"]                                                  # (n, 676, 8)
    A = np.maximum(Z, 0)
    blocks = A.reshape(n, 13, 2, 13, 2, -1).transpose(0, 1, 3, 5, 2, 4).reshape(n, 13, 13, -1, 4)
    winner = blocks.argmax(-1)
    flat = np.take_along_axis(blocks, winner[..., None], -1).reshape(n, -1)
    scores = flat @ p["W"] + p["c"]
    e = np.exp(scores - scores.max(1, keepdims=True))
    return {"patches": patches, "Z": Z, "blocks": blocks, "winner": winner, "flat": flat, "prob": e / e.sum(1, keepdims=True)}


def cnn_loss(p, x, y):
    return -np.log(cnn_forward(p, x)["prob"][np.arange(len(y)), y] + 1e-12).mean()


def cnn_backward(p, s, y):
    n, filters = len(y), p["K"].shape[1]
    d_scores = s["prob"].copy()
    d_scores[np.arange(n), y] -= 1                                                 # softmax + cross-entropy: p - y
    d_scores /= n
    d = {"W": s["flat"].T @ d_scores, "c": d_scores.sum(0)}
    d_flat = (d_scores @ p["W"].T).reshape(n, 13, 13, filters)
    d_blocks = np.zeros_like(s["blocks"])                                          # only the winner gets the gradient
    np.put_along_axis(d_blocks, s["winner"][..., None], d_flat[..., None], -1)
    d_A = d_blocks.reshape(n, 13, 13, filters, 2, 2).transpose(0, 1, 4, 2, 5, 3).reshape(n, 676, filters)
    d_Z = d_A * (s["Z"] > 0)                                                       # ReLU gate
    d["K"] = np.einsum("nwi,nwf->if", s["patches"], d_Z, optimize=True)            # sum over all windows
    d["b"] = d_Z.sum((0, 1))
    return d


def accuracy(p, x, y):
    return float(np.mean([(cnn_forward(p, x[i:i + 500])["prob"].argmax(1) == y[i:i + 500]).mean()
                          for i in range(0, len(x), 500)]))


def train_mnist(seed, epochs=5, batch=32, lr=0.1, images=5000):
    """The learning rate falls from 0.1 to 0: big steps first, small steps at the end."""
    x_train, y_train, x_test, y_test = load_mnist()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(x_train), images, replace=False)
    x, y, p = x_train[chosen], y_train[chosen], cnn_start(rng)
    first_kernels = p["K"].copy()
    scores, losses = [accuracy(p, x_test, y_test)], []
    steps = epochs * -(-images // batch)
    for _ in range(epochs):
        order = rng.permutation(images)
        for i in range(0, images, batch):
            pick = order[i:i + batch]
            s = cnn_forward(p, x[pick])
            losses.append(float(-np.log(s["prob"][np.arange(len(pick)), y[pick]] + 1e-12).mean()))
            d = cnn_backward(p, s, y[pick])
            now = lr * (1 - (len(losses) - 1) / steps)
            p = {k: p[k] - now * d[k] for k in p}
        scores.append(accuracy(p, x_test, y_test))
    return {"test": scores, "loss": losses, "K_first": first_kernels.T.tolist(), "K_last": p["K"].T.tolist()}


def gradient_check(h=1e-6):
    """Nudge a number up and down, measure the slope, and compare it with backpropagation."""
    x, y, _, _ = load_mnist()
    x, y, rng = x[:16].astype(float), y[:16], np.random.default_rng(0)
    p = {k: v.astype(float) for k, v in cnn_start(rng).items()}
    p["b"] += 0.05                       # not exactly 0: on a black background Z = b, the corner of ReLU
    d, worst = cnn_backward(p, cnn_forward(p, x), y), 0.0
    for name, values in p.items():
        for i in [np.unravel_index(k, values.shape) for k in range(0, values.size, max(1, values.size // 60))]:
            old, loss = values[i], []
            for values[i] in (old + h, old - h):
                loss.append(cnn_loss(p, x, y))
            values[i] = old
            worst = max(worst, abs((loss[0] - loss[1]) / (2 * h) - d[name][i]))
    return float(worst)


# ---------------------------------------------------------------- 3. vanishing gradients
def gradient_sizes(x, y, kind, seed, layers=8, width=64):
    """Mean size of dL/dW in every layer of a deep network, before any training."""
    rng = np.random.default_rng(seed)
    sizes = [784] + [width] * layers + [10]
    spread = (lambda a, b: np.sqrt(2 / (a + b))) if kind == "sigmoid" else (lambda a, b: np.sqrt(2 / a))
    W = [rng.normal(0, spread(a, b), (a, b)) for a, b in zip(sizes, sizes[1:])]
    a, kept = x.reshape(len(x), -1).astype(float), []
    for w in W[:-1]:                                                               # forward
        z = a @ w
        kept.append((a, z))
        a = 1 / (1 + np.exp(-z)) if kind == "sigmoid" else np.maximum(z, 0)
    scores = a @ W[-1]
    e = np.exp(scores - scores.max(1, keepdims=True))
    delta = e / e.sum(1, keepdims=True)
    delta[np.arange(len(y)), y] -= 1
    out = [np.abs(a.T @ delta / len(y)).mean()]
    delta = delta @ W[-1].T
    for w, (a, z) in zip(W[-2::-1], kept[::-1]):                                   # backward
        g = 1 / (1 + np.exp(-z))
        delta = delta * (g * (1 - g) if kind == "sigmoid" else z > 0)
        out.append(np.abs(a.T @ delta / len(y)).mean())
        delta = delta @ w.T
    return [float(v) for v in out[::-1]]                                           # layer 1 first


if __name__ == "__main__":
    begin = time.time()
    kernels, losses = learn_filter()
    keep = (0, 10, 100, 3000)
    print("learned filter:\n", kernels[-1].round(2), "\nloss", losses[0], "->", losses[-1])
    data = load_mnist()                                          # downloads once, before the workers start
    gap = gradient_check()
    print(f"gradient check: largest difference {gap:.1e}")
    with Pool(3) as pool:
        runs = pool.map(train_mnist, range(5), chunksize=1)
    for seed, run in enumerate(runs):
        print(f"digits, run {seed}: " + " ".join(f"{s:.1%}" for s in run["test"]))
    sizes = {kind: [gradient_sizes(data[0][:256], data[1][:256], kind, seed) for seed in range(5)] for kind in ("sigmoid", "relu")}
    for kind, v in sizes.items():
        print(kind, " ".join(f"{m:.1e}" for m in np.mean(v, axis=0)))
    results = {"learn_filter": {"steps": keep, "kernels": [kernels[k].tolist() for k in keep], "loss": losses},
               "gradient_check": gap, "mnist": runs, "vanishing": sizes}
    short = json.loads(json.dumps(results), parse_float=lambda v: float(f"{float(v):.5g}"))
    (HERE / "results.json").write_text(json.dumps(short))
    print(f"wrote results.json after {time.time() - begin:.0f} s")
