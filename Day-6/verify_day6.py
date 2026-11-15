"""Check every number in Day-6/README.md and learning.txt.

    python verify_day6.py

Needs only NumPy (no TensorFlow). Each check prints PASS or FAIL and the script
exits with code 1 if anything fails, so it can run as a test.
"""
import sys

import numpy as np

failures = 0


def check(name, got, expected):
    global failures
    ok = np.allclose(got, expected) if isinstance(expected, (np.ndarray, float)) else got == expected
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: got {got!r}" + ("" if ok else f", expected {expected!r}"))
    failures += not ok


# ---------------------------------------------------------------- formulas
def out_size(n, f, p=0, s=1):
    """Output size of a conv or pooling layer: floor((n + 2p - f) / s) + 1."""
    return (n + 2 * p - f) // s + 1


def conv_params(f, c_in, filters, groups=1):
    """(f * f * c_in/groups + 1) * filters."""
    return (f * f * (c_in // groups) + 1) * filters


def dense_params(n_in, n_out):
    return n_in * n_out + n_out


def pool2d(x, size=2, stride=2, mode="max"):
    """Pool one 2-D channel with a size x size window."""
    h, w = x.shape
    oh, ow = out_size(h, size, 0, stride), out_size(w, size, 0, stride)
    out = np.empty((oh, ow))
    for i in range(oh):
        for j in range(ow):
            win = x[i * stride:i * stride + size, j * stride:j * stride + size]
            out[i, j] = win.max() if mode == "max" else win.mean()
    return out


MiB, GiB = 1024 ** 2, 1024 ** 3

print("\n== 1. Memory problem: 228x228x3 image, 100 filters of 3x3 (float32) ==")
side = out_size(228, 3)
check("conv output side", side, 226)
values = side * side * 100
check("values in the feature maps (226*226*100)", values, 5_107_600)
check("bytes for one image", values * 4, 20_430_400)
check("MiB for one image", round(values * 4 / MiB, 2), 19.48)
check("GiB for 100 images", round(100 * values * 4 / GiB, 2), 1.90)
check("GiB for 1000 images", round(1000 * values * 4 / GiB, 2), 19.03)
wrong = 226 * 226 * 3 * 100 * 4
check("MiB with the extra x3 (the mistake)", round(wrong / MiB, 2), 58.45)
pooled = out_size(226, 2, 0, 2)
check("side after 2x2 max pool, stride 2", pooled, 113)
check("MiB after pooling, one image", round(pooled * pooled * 100 * 4 / MiB, 2), 4.87)
check("GiB after pooling, 1000 images", round(1000 * pooled * pooled * 100 * 4 / GiB, 2), 4.76)

print("\n== 2. Pooling worked example ==")
X = np.array([[1, 3, 2, 1],
              [4, 6, 5, 0],
              [3, 1, 1, 2],
              [0, 2, 4, 8]], dtype=float)
check("max pool 2x2 s2", pool2d(X, mode="max"), np.array([[6., 5.], [3., 8.]]))
check("avg pool 2x2 s2", pool2d(X, mode="avg"), np.array([[3.5, 2.], [1.5, 3.75]]))
check("global max", float(X.max()), 8.0)
check("global average (43 / 16)", float(X.mean()), 2.6875)
check("3x3 max pool, stride 1, on 4x4", pool2d(X, 3, 1), np.array([[6., 6.], [6., 8.]]))

print("\n== 3. LeNet-5: paper version (32x32 input) ==")
check("C1 side", out_size(32, 5), 28)
check("C1 params (5*5*1+1)*6", conv_params(5, 1, 6), 156)
check("C1 connections 156*28*28", 156 * 28 * 28, 122_304)
check("S2 side", out_size(28, 2, 0, 2), 14)
check("S2 params (2 per map)", 2 * 6, 12)
# C3 connection table: 6 maps see 3 S2 maps, 9 maps see 4, 1 map sees all 6
c3 = 6 * (25 * 3 + 1) + 9 * (25 * 4 + 1) + 1 * (25 * 6 + 1)
check("C3 params (partial connection table)", c3, 1_516)
check("C3 side", out_size(14, 5), 10)
check("S4 side", out_size(10, 2, 0, 2), 5)
check("S4 params", 2 * 16, 32)
check("C5 params (5*5*16+1)*120", conv_params(5, 16, 120), 48_120)
check("F6 params", dense_params(120, 84), 10_164)
check("Output params (84 x 10 RBF centres)", 84 * 10, 840)
check("LeNet-5 paper total", 156 + 12 + c3 + 32 + 48_120 + 10_164 + 840, 60_840)

print("\n== 4. LeNet-5: modern Keras version ==")
lenet = [conv_params(5, 1, 6), conv_params(5, 6, 16), conv_params(5, 16, 120),
         dense_params(120, 84), dense_params(84, 10)]
check("conv2 params (5*5*6+1)*16", lenet[1], 2_416)
check("Dense(10) params", lenet[4], 850)
check("LeNet-5 Keras total", sum(lenet), 61_706)

print("\n== 5. AlexNet: single-stream version (227x227x3 input) ==")
s1 = out_size(227, 11, 0, 4); check("Conv1 side (227-11)/4+1", s1, 55)
p1 = out_size(s1, 3, 0, 2); check("Pool1 side (55-3)/2+1", p1, 27)
s2 = out_size(p1, 5, 2, 1); check("Conv2 side (27+4-5)/1+1", s2, 27)
p2 = out_size(s2, 3, 0, 2); check("Pool2 side", p2, 13)
s3 = out_size(p2, 3, 1, 1); check("Conv3/4/5 side", s3, 13)
p3 = out_size(s3, 3, 0, 2); check("Pool3 side", p3, 6)
check("flatten 6*6*256", p3 * p3 * 256, 9_216)
check("224 input does not work: (224-11)/4", (224 - 11) / 4, 53.25)
alex = {
    "Conv1": conv_params(11, 3, 96),
    "Conv2": conv_params(5, 96, 256),
    "Conv3": conv_params(3, 256, 384),
    "Conv4": conv_params(3, 384, 384),
    "Conv5": conv_params(3, 384, 256),
    "FC6": dense_params(9_216, 4_096),
    "FC7": dense_params(4_096, 4_096),
    "FC8": dense_params(4_096, 1_000),
}
expected = {"Conv1": 34_944, "Conv2": 614_656, "Conv3": 885_120, "Conv4": 1_327_488,
            "Conv5": 884_992, "FC6": 37_752_832, "FC7": 16_781_312, "FC8": 4_097_000}
for k in alex:
    check(f"{k} params", alex[k], expected[k])
total = sum(alex.values())
check("AlexNet total", total, 62_378_344)
conv_total = sum(v for k, v in alex.items() if k.startswith("Conv"))
check("conv layers total", conv_total, 3_747_200)
check("FC share of params (%)", round(100 * (total - conv_total) / total, 1), 94.0)
grouped = (alex["Conv1"] + conv_params(5, 96, 256, groups=2) + alex["Conv3"]
           + conv_params(3, 384, 384, groups=2) + conv_params(3, 384, 256, groups=2)
           + alex["FC6"] + alex["FC7"] + alex["FC8"])
check("AlexNet with the paper's 2-GPU groups", grouped, 60_965_224)

check("FC6 share of params (%)", round(100 * alex["FC6"] / total, 1), 60.5)
check("global avg pool shrinks FC6 input by", 9_216 // 256, 36)

print("\n== 6. Multiply-adds (out_h * out_w * filters * f * f * C_in) ==")
macs = {
    "Conv1": 55 * 55 * 96 * 11 * 11 * 3,
    "Conv2": 27 * 27 * 256 * 5 * 5 * 96,
    "Conv3": 13 * 13 * 384 * 3 * 3 * 256,
    "Conv4": 13 * 13 * 384 * 3 * 3 * 384,
    "Conv5": 13 * 13 * 256 * 3 * 3 * 384,
    "FC6": 9_216 * 4_096, "FC7": 4_096 * 4_096, "FC8": 4_096 * 1_000,
}
check("Conv1 multiply-adds", macs["Conv1"], 105_415_200)
check("Conv2 multiply-adds", macs["Conv2"], 447_897_600)
check("AlexNet total multiply-adds", sum(macs.values()), 1_135_256_096)
conv_macs = sum(v for k, v in macs.items() if k.startswith("Conv"))
check("conv share of multiply-adds (%)", round(100 * conv_macs / sum(macs.values())), 95)
check("conv1 output MiB per image", round(55 * 55 * 96 * 4 / MiB, 2), 1.11)
lenet_macs = 28 * 28 * 6 * 25 + 10 * 10 * 16 * 25 * 6 + 120 * 25 * 16 + 120 * 84 + 84 * 10
check("LeNet-5 multiply-adds", lenet_macs, 416_520)
check("AlexNet / LeNet-5 params", round(total / sum(lenet)), 1_011)
check("AlexNet / LeNet-5 multiply-adds", round(sum(macs.values()) / lenet_macs), 2_726)

print("\n== 7. Day-5 model with and without pooling (MNIST 28x28) ==")
no_pool = conv_params(3, 1, 32) + 2 * conv_params(3, 32, 32) + dense_params(28 * 28 * 32, 128) + dense_params(128, 10)
check("Day-5 'same' model (no pooling)", no_pool, 3_231_498)
# conv -> pool -> conv -> pool -> conv -> pool : 28 -> 14 -> 7 -> 3
with_pool = conv_params(3, 1, 32) + 2 * conv_params(3, 32, 32) + dense_params(3 * 3 * 32, 128) + dense_params(128, 10)
check("same model, 2x2 max pool after each conv", with_pool, 57_098)

print()
if failures:
    print(f"{failures} check(s) FAILED")
    sys.exit(1)
print("All checks passed.")
