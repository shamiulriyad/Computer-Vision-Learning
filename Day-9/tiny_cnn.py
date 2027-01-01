"""The smallest CNN that still has every part: conv, ReLU, max pool, flatten, dense, sigmoid.

    python tiny_cnn.py      # prints one forward pass, one backward pass and one update

5x5 image -> 2x2 filter -> ReLU -> 2x2 max pool -> flatten -> 1 neuron -> probability
It has 10 numbers to learn: 4 filter weights + 1 bias, 4 dense weights + 1 bias.
The README, the notebook, the lab and verify_day9.py all use these numbers. Needs only NumPy.
"""
import numpy as np

X = np.array([[1, 0, 2, 2, 1],
              [2, 2, 1, 0, 1],
              [0, 1, 0, 2, 2],
              [0, 2, 0, 0, 0],
              [2, 1, 0, 2, 1]], dtype=float)
Y = 1.0                                            # the right answer: "yes"
LEARNING_RATE = 0.1


def start():
    """The 10 numbers before training."""
    return {"K": np.array([[0.5, 1.0], [-1.0, -0.5]]), "b": -0.5,
            "w": np.array([-1.0, -0.5, -1.0, 0.5]), "c": 0.5}


def forward(p, x=X, y=Y):
    """Left to right: from the image to the loss. Every step is kept, the backward pass needs it."""
    Z = np.array([[(x[i:i + 2, j:j + 2] * p["K"]).sum() + p["b"] for j in range(4)] for i in range(4)])
    A = np.maximum(Z, 0)                                                      # ReLU
    P = np.array([[A[i:i + 2, j:j + 2].max() for j in (0, 2)] for i in (0, 2)])
    f = P.ravel()                                                             # flatten
    z = f @ p["w"] + p["c"]                                                   # dense
    prob = 1 / (1 + np.exp(-z))                                               # sigmoid
    loss = -(y * np.log(prob) + (1 - y) * np.log(1 - prob))                   # binary cross-entropy
    return {"Z": Z, "A": A, "P": P, "f": f, "z": z, "prob": prob, "loss": loss}


def backward(p, s, x=X, y=Y):
    """Right to left: d[name] says how much the loss changes when that number grows a little."""
    d = {}
    d["z"] = s["prob"] - y                                                    # sigmoid + cross-entropy together
    d["w"], d["c"] = d["z"] * s["f"], d["z"]                                  # dense
    d["P"] = (d["z"] * p["w"]).reshape(2, 2)                                  # back to the 2x2 shape
    d["A"] = np.zeros((4, 4))                                                 # max pool: only the winner gets it
    for i in range(2):
        for j in range(2):
            r, c = np.unravel_index(s["A"][2 * i:2 * i + 2, 2 * j:2 * j + 2].argmax(), (2, 2))
            d["A"][2 * i + r, 2 * j + c] = d["P"][i, j]
    d["Z"] = d["A"] * (s["Z"] > 0)                                            # ReLU: open or closed
    d["K"] = np.array([[(x[m:m + 4, n:n + 4] * d["Z"]).sum() for n in range(2)] for m in range(2)])
    d["b"] = d["Z"].sum()
    d["X"] = np.zeros((5, 5))                                                 # for a conv layer before this one
    for i in range(4):
        for j in range(4):
            d["X"][i:i + 2, j:j + 2] += d["Z"][i, j] * p["K"]
    return d


def update(p, d, lr=LEARNING_RATE):
    """One step of gradient descent: new = old - learning rate * gradient."""
    return {k: p[k] - lr * d[k] for k in p}


def train(steps, lr=LEARNING_RATE):
    """The loss before every step, and the numbers at the end."""
    p, losses = start(), []
    for _ in range(steps):
        s = forward(p)
        losses.append(s["loss"])
        p = update(p, backward(p, s), lr)
    return p, losses


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    p = start()
    s = forward(p)
    d = backward(p, s)
    for title, values in (("FORWARD", s), ("BACKWARD (dL/d...)", d), ("AFTER ONE UPDATE", update(p, d))):
        print(f"\n=== {title} ===")
        for name, v in values.items():
            print(f"{name} =", np.array2string(np.asarray(v), prefix=f"{name} = "))
    after = forward(update(p, d))
    print(f"\nprobability {s['prob']:.3f} -> {after['prob']:.3f}    loss {s['loss']:.3f} -> {after['loss']:.3f}")
