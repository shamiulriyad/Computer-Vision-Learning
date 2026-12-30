"""Check the architecture numbers in day-7/README.md and learning.txt.

    python verify_day7.py

Plain Python, no TensorFlow: every size, parameter count, receptive field and multiply-add is
worked out from the formulas. Prints PASS or FAIL per check, exits with code 1 if anything fails.
"""
import sys

failures = checks = 0


def check(name, got, expected):
    global failures, checks
    ok = got == expected
    checks += 1
    failures += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {got!r}" + ("" if ok else f", expected {expected!r}"))


def conv(f, c_in, c_out, bias=True):
    return (f * f * c_in + bias) * c_out


def dense(n_in, n_out):
    return n_in * n_out + n_out


def bn(c):
    return 4 * c          # gamma, beta, moving mean, moving variance (Keras counts all four)


print("\n== 1. VGG16: all 16 weight layers ==")
CFG = [(1, [64, 64]), (2, [128, 128]), (3, [256] * 3), (4, [512] * 3), (5, [512] * 3)]
EXPECTED = {  # name: (size, params, receptive field)
    "block1_conv1": (224, 1_792, 3), "block1_conv2": (224, 36_928, 5),
    "block2_conv1": (112, 73_856, 10), "block2_conv2": (112, 147_584, 14),
    "block3_conv1": (56, 295_168, 24), "block3_conv2": (56, 590_080, 32), "block3_conv3": (56, 590_080, 40),
    "block4_conv1": (28, 1_180_160, 60), "block4_conv2": (28, 2_359_808, 76), "block4_conv3": (28, 2_359_808, 92),
    "block5_conv1": (14, 2_359_808, 132), "block5_conv2": (14, 2_359_808, 164), "block5_conv3": (14, 2_359_808, 196),
}
size, c_in, rf, jump, conv_total, macs = 224, 3, 1, 1, 0, 0
for block, filters in CFG:
    for i, c in enumerate(filters, 1):
        rf += 2 * jump                                  # a 3x3 filter adds 2 steps of the current jump
        p = conv(3, c_in, c)
        check(f"block{block}_conv{i} (size, params, receptive field)", (size, p, rf),
              EXPECTED[f"block{block}_conv{i}"])
        macs += size * size * c * 9 * c_in
        conv_total, c_in = conv_total + p, c
    rf, jump, size = rf + jump, jump * 2, size // 2     # 2x2 max pool, stride 2
check("size after the 5th pool", size, 7)
check("receptive field after the 5th pool", rf, 212)
check("flatten 7*7*512", size * size * 512, 25_088)
fc = [dense(25_088, 4_096), dense(4_096, 4_096), dense(4_096, 1_000)]
check("fc1, fc2, predictions params", fc, [102_764_544, 16_781_312, 4_097_000])
vgg = conv_total + sum(fc)
check("conv params", conv_total, 14_714_688)
check("VGG16 total", vgg, 138_357_544)
check("FC share of params (%)", round(100 * sum(fc) / vgg, 1), 89.4)
check("fc1 share of params (%)", round(100 * fc[0] / vgg, 1), 74.3)
fc_macs = 25_088 * 4_096 + 4_096 * 4_096 + 4_096 * 1_000
check("conv multiply-adds", macs, 15_346_630_656)
check("total multiply-adds (billions)", round((macs + fc_macs) / 1e9, 2), 15.47)
check("conv share of multiply-adds (%)", round(100 * macs / (macs + fc_macs), 1), 99.2)
check("weights file at 4 bytes each (MB, 1e6)", round(vgg * 4 / 1e6), 553)

print("\n== 2. Why only 3x3 filters? (C channels in and out, no bias) ==")
check("two 3x3 see 5x5, three see 7x7", (1 + 2 + 2, 1 + 2 + 2 + 2), (5, 7))
check("three 3x3 vs one 7x7, weights / C^2", (3 * 9, 49), (27, 49))
check("saving (%)", round(100 * (1 - 27 / 49)), 45)

print("\n== 3. ResNet50 ==")


def bottleneck(c_in, c, shortcut):
    p = conv(1, c_in, c) + bn(c) + conv(3, c, c) + bn(c) + conv(1, c, 4 * c) + bn(4 * c)
    return p + (conv(1, c_in, 4 * c) + bn(4 * c) if shortcut else 0)


total, c_in, n_layers = conv(7, 3, 64) + bn(64), 64, 1
check("conv1 + batch norm", total, 9_728)
for c, n in [(64, 3), (128, 4), (256, 6), (512, 3)]:
    for b in range(n):
        total += bottleneck(c_in, c, shortcut=b == 0)
        c_in, n_layers = 4 * c, n_layers + 3
total += dense(2_048, 1_000)
check("layers with weights on the main path", n_layers + 1, 50)
check("ResNet50 total", total, 25_636_712)
check("bottleneck conv weights at 512 channels", conv(1, 512, 128, 0) + conv(3, 128, 128, 0) + conv(1, 128, 512, 0),
      278_528)
check("two plain 3x3 convs at 512 channels", 2 * conv(3, 512, 512, 0), 4_718_592)
check("bottleneck is smaller by (x)", round(4_718_592 / 278_528, 1), 16.9)

print("\n== 4. InceptionV3 ==")
check("mixed0 channels: 1x1 + 5x5 + double 3x3 + pool", 64 + 64 + 96 + 32, 256)
check("5x5 on 192 channels directly", conv(5, 192, 64, 0), 307_200)
check("1x1 to 48, then 5x5", conv(1, 192, 48, 0) + conv(5, 48, 64, 0), 86_016)
check("saving (x)", round(307_200 / 86_016, 1), 3.6)
check("1x7 + 7x1 instead of 7x7 (weights / C^2)", (7 + 7, 49), (14, 49))

print("\n== 5. MobileNetV2 ==")
check("normal 3x3 conv, 144 -> 144", conv(3, 144, 144, 0), 186_624)
check("depthwise 3x3 on 144", 9 * 144, 1_296)
check("depthwise + pointwise 1x1", 9 * 144 + conv(1, 144, 144, 0), 22_032)
check("saving (x)", round(186_624 / 22_032, 1), 8.5)

print("\n== 6. EfficientNetB0 ==")
check("compound scaling a * b^2 * g^2 (about 2)", round(1.2 * 1.1 ** 2 * 1.15 ** 2, 2), 1.92)
check("SE on 480 channels, squeeze to 20", conv(1, 480, 20) + conv(1, 20, 480), 19_700)

print("\n== 7. Size against VGG16 ==")
for name, p, x in [("ResNet50", 25_636_712, 5.4), ("InceptionV3", 23_851_784, 5.8),
                   ("MobileNetV2", 3_538_984, 39.1), ("EfficientNetB0", 5_330_571, 26.0)]:
    check(f"VGG16 / {name}", round(vgg / p, 1), x)

print()
if failures:
    print(f"{failures} of {checks} checks FAILED")
    sys.exit(1)
print(f"All {checks} checks passed.")
