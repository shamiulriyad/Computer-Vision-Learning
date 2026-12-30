"""Look inside pretrained CNNs and save what every layer sees.

    python make_figures.py vgg16            feature maps of all 16 weight layers + 5 pools
    python make_figures.py vgg16_patterns   the pattern each VGG16 filter likes best (2 minutes;
                                            add 1-5 for one block only)
    python make_figures.py vgg16_tests      what each layer notices (colour / layout tests)
    python make_figures.py resnet50 | inceptionv3 | mobilenetv2 | efficientnetb0
    python make_figures.py figures          the README figures (run this last)

Run ONE part at a time: each part loads one model, so 8 GB of RAM is enough.
Needs tensorflow, matplotlib and pillow. The weights download on the first run
(VGG16 is 528 MB, the others 14-100 MB).

Output: images/lab/*.jpg (pictures for the explorer page), lab_data/*.js (numbers for it),
        images/*.png and *.jpg (figures for the README).
"""
import json
import os
import sys
import time
from pathlib import Path

# TensorFlow 2.22 + oneDNN takes minutes instead of a second for ONE photo on some AMD laptops
# (block1_conv2: over 14 s with oneDNN, 0.02 s without). Must be set before importing tensorflow.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PHOTO = HERE.parent / "Day-2" / "data" / "images.jpg"
IMG, LAB, DATA = HERE / "images", HERE / "images" / "lab", HERE / "lab_data"
for d in (IMG, LAB, DATA):
    d.mkdir(exist_ok=True)

TILE = 128          # size of one feature map in the saved pictures
N_SHOW = 6          # feature maps shown per layer
SURFACE, INK, INK_2 = "#fcfcfb", "#0b0b0b", "#52514e"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"


# ------------------------------------------------------------------ helpers
def load_photo(size, path=PHOTO):
    """Centre-crop to a square (no stretching) and resize. Returns uint8 (size, size, 3)."""
    im = Image.open(path).convert("RGB")
    s = min(im.size)
    left, top = (im.width - s) // 2, (im.height - s) // 2
    return np.array(im.crop((left, top, left + s, top + s)).resize((size, size), Image.LANCZOS))


def strongest(fmap, n=N_SHOW):
    """The n channels with the highest mean |activation| on this photo."""
    return np.argsort(-np.abs(fmap).mean(axis=(0, 1)))[:n]


def colour_tile(m, size=TILE):
    """One feature map -> viridis picture. Dark = no response, yellow = strongest response."""
    m = m - m.min()
    m = m / (m.max() + 1e-8)
    rgb = (plt.cm.viridis(m)[..., :3] * 255).astype(np.uint8)
    return np.array(Image.fromarray(rgb).resize((size, size), Image.NEAREST))


def row(tiles, gap=6):
    h, w = tiles[0].shape[:2]
    out = np.full((h, len(tiles) * (w + gap) - gap, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        out[:, i * (w + gap):i * (w + gap) + w] = t
    return out


def save_jpg(arr, name):
    Image.fromarray(arr).save(LAB / name, quality=86, optimize=True)
    return f"images/lab/{name}"


def vector_strip(v, cols):
    """A long 1-D layer (fc1, avg_pool...) drawn as a block of pixels, one pixel per neuron."""
    rows = int(np.ceil(len(v) / cols))
    grid = np.zeros(rows * cols)
    grid[:len(v)] = v
    grid = grid.reshape(rows, cols)
    grid = grid / (grid.max() + 1e-8)
    rgb = (plt.cm.viridis(grid)[..., :3] * 255).astype(np.uint8)
    k = max(1, 800 // cols)
    return np.array(Image.fromarray(rgb).resize((cols * k, rows * k), Image.NEAREST))


def write_js(key, payload):
    text = json.dumps(payload, ensure_ascii=False, indent=1)
    (DATA / f"{key}.js").write_text(f"window.LAB = window.LAB || {{}};\nwindow.LAB[{key!r}] = {text};\n",
                                    encoding="utf-8")
    print(f"wrote lab_data/{key}.js")


def read_js(key):
    text = (DATA / f"{key}.js").read_text(encoding="utf-8")
    return json.loads(text.split("] = ", 1)[1].rsplit(";", 1)[0])


def layer_params(layer):
    return int(sum(np.prod(w.shape) for w in layer.weights))


def grad_cam(model, x, conv_layer, class_index):
    """Grad-CAM (Selvaraju et al., 2017): which places made the class score go up?"""
    import tensorflow as tf
    import keras
    sub = keras.Model(model.inputs, [model.get_layer(conv_layer).output, model.output])
    with tf.GradientTape() as tape:
        fmap, prob = sub(x, training=False)
        score = tf.math.log(prob[:, class_index] + 1e-8)
    grad = tape.gradient(score, fmap)
    weights = tf.reduce_mean(grad, axis=(1, 2), keepdims=True)   # importance of each channel
    cam = tf.nn.relu(tf.reduce_sum(weights * fmap, axis=-1))[0].numpy()
    return cam / (cam.max() + 1e-8)


def overlay(photo, cam):
    size = photo.shape[0]
    big = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)) / 255
    heat = plt.cm.inferno(big)[..., :3] * 255
    a = (0.25 + 0.55 * big)[..., None]
    return (photo * (1 - a) + heat * a).clip(0, 255).astype(np.uint8)


def top5(preds):
    import keras
    out = keras.applications.imagenet_utils.decode_predictions(preds, top=5)[0]
    return [[name.replace("_", " "), round(float(p), 4)] for _, name, p in out]


# ------------------------------------------------------------------ VGG16
def vgg_dense_weights(name):
    """Read W and b of fc1, fc2 or predictions from the official Keras weights file.

    The full Keras VGG16 grew to 3.4 GB of RAM on our 8 GB laptop and started swapping.
    Reading one matrix at a time and doing relu(x @ W + b) ourselves needs about 0.4 GB.
    """
    import h5py
    import keras
    file = "vgg16_weights_tf_dim_ordering_tf_kernels.h5"
    path = keras.utils.get_file(file, "https://storage.googleapis.com/tensorflow/keras-applications/vgg16/" + file,
                                cache_subdir="models", file_hash="64373286793e3c8b2b4e3219cbf3544b")
    with h5py.File(path) as f:
        return f[name][f"{name}_W_1:0"][:], f[name][f"{name}_b_1:0"][:]


def vgg_dense_forward(pool5):
    """block5_pool (7, 7, 512) -> outputs of fc1, fc2 and predictions."""
    outs, h = {}, pool5.reshape(-1)
    for name in ("fc1", "fc2", "predictions"):
        w, b = vgg_dense_weights(name)
        h = h @ w + b
        if name == "predictions":
            h = np.exp(h - h.max())
            h /= h.sum()                                             # softmax
        else:
            h = np.maximum(h, 0)                                     # ReLU
        outs[name] = h
    return outs


def vgg_grad_cam(conv5, outs):
    """Grad-CAM on block5_conv3 with the chain rule written out, last layer first."""
    p = outs["predictions"]
    g = -p
    g[p.argmax()] += 1                                               # d log(p_best) / d logits
    g = (vgg_dense_weights("predictions")[0] @ g) * (outs["fc2"] > 0)
    g = (vgg_dense_weights("fc2")[0] @ g) * (outs["fc1"] > 0)
    g = (vgg_dense_weights("fc1")[0] @ g).reshape(7, 7, 512)         # gradient at block5_pool
    # Max pooling hands each gradient to exactly one of its 4 inputs, so the sum per channel is unchanged.
    channel_weights = g.sum(axis=(0, 1)) / (14 * 14)
    cam = np.maximum((conv5 * channel_weights).sum(axis=-1), 0)
    return cam / cam.max()


def run_vgg16():
    from keras.applications import vgg16
    import keras
    model = vgg16.VGG16(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    photo = load_photo(224)
    save_jpg(photo, "photo.jpg")
    x = vgg16.preprocess_input(photo[None].astype("float32"))
    names = [l.name for l in model.layers if l.name.startswith("block")]
    outs = keras.Model(model.inputs, [model.get_layer(n).output for n in names]).predict(x, verbose=0)
    acts = {n: o[0] for n, o in zip(names, outs)}
    params = {n: layer_params(model.get_layer(n)) for n in names}
    dense = vgg_dense_forward(acts["block5_pool"])
    params |= {"fc1": 25_088 * 4_096 + 4_096, "fc2": 4_096 * 4_096 + 4_096, "predictions": 4_096 * 1_000 + 1_000}
    total = sum(params.values())
    assert total == 138_357_544

    layers = []
    for name, a in (acts | dense).items():
        item = {"name": name, "shape": list(a.shape), "params": params[name],
                "zeros": round(float((a == 0).mean()), 3)}
        if a.ndim == 3:
            ch = strongest(a)
            item["channels"] = [int(c) for c in ch]
            item["maps"] = save_jpg(row([colour_tile(a[..., c]) for c in ch]), f"vgg16_{name}.jpg")
        elif len(a) == 4096:
            item["maps"] = save_jpg(vector_strip(a, 128), f"vgg16_{name}.jpg")
        layers.append(item)

    preds = dense["predictions"][None]
    cam = vgg_grad_cam(acts["block5_conv3"], dense)
    # The 64 first-layer filters are 3x3x3: small enough to look at directly.
    w = model.get_layer("block1_conv1").get_weights()[0]           # (3, 3, 3, 64)
    w = w[:, :, ::-1]                                              # VGG weights are BGR -> RGB
    tiles = []
    for k in range(64):
        f = w[..., k]
        f = 0.5 + 0.5 * f / np.abs(f).max()
        tiles.append(np.array(Image.fromarray((f * 255).astype(np.uint8)).resize((42, 42), Image.NEAREST)))
    filt = np.concatenate([np.pad(row(tiles[r * 16:(r + 1) * 16], 6), ((0, 6), (0, 0), (0, 0)),
                                  constant_values=255) for r in range(4)])
    write_js("vgg16", {"total": total, "input": 224, "layers": layers, "top5": top5(preds),
                       "cam": save_jpg(overlay(photo, cam), "vgg16_cam.jpg"),
                       "filters": save_jpg(filt, "vgg16_first_filters.jpg")})
    print(top5(preds))


def run_vgg16_patterns(only_block=None, steps=20):
    """Activation maximisation: start from noise, change the PIXELS to make one filter fire."""
    import keras
    import tensorflow as tf
    from keras.applications import vgg16
    base = vgg16.VGG16(weights="imagenet", include_top=False)
    base.trainable = False
    lab = read_js("vgg16")
    for item in lab["layers"]:
        name = item["name"]
        if "conv" not in name or (only_block and name[5] != only_block):
            continue
        t0 = time.time()
        block = int(name[5])
        size = {1: 48, 2: 64, 3: 96, 4: 128, 5: 144}[block]
        ch = tf.constant(item["channels"][:N_SHOW])
        layer = base.get_layer(name)
        layer.activation = keras.activations.linear    # climb the value BEFORE ReLU: a silent filter has no gradient after it
        sub = keras.Model(base.inputs, layer.output)
        rng = tf.random.Generator.from_seed(7)
        img = tf.Variable(rng.normal((len(ch), size, size, 3), 0.0, 8.0))

        def scores(im):
            f = tf.gather(sub(im, training=False), ch, axis=-1)          # (n images, h, w, n filters)
            return tf.linalg.diag_part(tf.reduce_mean(f, axis=(1, 2)))   # image k scored by filter k

        @tf.function
        def step(shift):
            with tf.GradientTape() as tape:
                loss = tf.reduce_sum(scores(tf.roll(img, shift, axis=(1, 2))))   # jitter = cleaner image
            g = tape.gradient(loss, img)
            g /= tf.sqrt(tf.reduce_mean(tf.square(g), axis=(1, 2, 3), keepdims=True)) + 1e-8
            img.assign(tf.clip_by_value(img + 9.0 * g, -124.0, 132.0))

        before = scores(img).numpy()
        for _ in range(steps):
            step(tf.random.uniform((2,), -4, 5, dtype=tf.int32))
        after = scores(img).numpy()
        im = img.numpy()[..., ::-1]                                  # BGR -> RGB
        tiles = []
        for k in range(len(ch)):
            v = im[k] - im[k].mean()
            v = (v / (v.std() + 1e-5) * 0.2 + 0.5).clip(0, 1)
            if block == 1:                                           # flat colours: show the true colour
                v = ((im[k] + [123.68, 116.78, 103.94]) / 255).clip(0, 1)
            tiles.append(np.array(Image.fromarray((v * 255).astype(np.uint8)).resize((TILE, TILE), Image.BICUBIC)))
        save_jpg(row(tiles), f"vgg16_{name}_pattern.jpg")
        print(f"{name}: mean activation {before.mean():.1f} -> {after.mean():.1f}  ({time.time() - t0:.0f} s)",
              flush=True)
        layer.activation = keras.activations.relu
        assert (after > before).all(), f"{name}: a filter did not respond more to its own pattern"


def shuffle_blocks(im, grid, rng):
    s = im.shape[0] // grid
    blocks = [im[r * s:(r + 1) * s, c * s:(c + 1) * s] for r in range(grid) for c in range(grid)]
    order = rng.permutation(len(blocks))
    return np.concatenate([np.concatenate([blocks[order[r * grid + c]] for c in range(grid)], 1)
                           for r in range(grid)], 0)


def run_vgg16_tests():
    """Change the photo in one way and measure how much each layer's channel strengths change.

    Channel strength = mean over all positions, so WHERE a feature is does not count, only HOW MUCH
    of it there is. change = |a - b| / |a|. Average over the 7 photos in Day-2/data.
    """
    import keras
    from keras.applications import vgg16
    base = vgg16.VGG16(weights="imagenet", include_top=False)
    names = [l.name for l in base.layers if "conv" in l.name]
    sub = keras.Model(base.inputs, [keras.ops.mean(base.get_layer(n).output, axis=(1, 2)) for n in names])
    rng = np.random.default_rng(0)
    photos = [load_photo(224, p) for p in sorted((HERE.parent / "Day-2" / "data").glob("*.jpg"))]
    colour_photos = [p for p in photos if np.abs(p[..., 0].astype(int) - p[..., 2]).mean() > 3]

    def features(batch):
        return sub.predict(vgg16.preprocess_input(np.stack(batch).astype("float32")), verbose=0, batch_size=4)

    def change(a, b):
        return [float(np.mean(np.linalg.norm(u - v, axis=1) / np.linalg.norm(u, axis=1))) for u, v in zip(a, b)]

    def gray(im):
        g = im @ np.array([0.299, 0.587, 0.114])
        return np.repeat(g[..., None], 3, -1).round().astype(np.uint8)

    full, col = features(photos), features(colour_photos)
    result = {"layers": names, "photos": len(photos), "colour_photos": len(colour_photos),
              "gray": change(col, features([gray(p) for p in colour_photos])),
              "shuffle": change(full, features([shuffle_blocks(p, 4, rng) for p in photos])),
              "mirror": change(full, features([p[:, ::-1] for p in photos]))}
    for k in ("gray", "shuffle", "mirror"):
        result[k] = [round(v, 3) for v in result[k]]
        print(k, dict(zip(names, result[k])))
    write_js("vgg16_tests", result)


# ------------------------------------------------------------------ the other four
def run_blocks(key, module, builder, size, picks, cam_layer, inside):
    """Feature maps after every block, prediction, Grad-CAM, and a look INSIDE one block."""
    import keras
    model = builder(weights="imagenet")
    photo = load_photo(size)
    x = module.preprocess_input(photo[None].astype("float32"))
    picks = picks(model)
    extra = inside["layers"](model)
    names = list(dict.fromkeys([n for n, _ in picks] + list(extra.values())))
    outs = dict(zip(names, keras.Model(model.inputs, [model.get_layer(n).output for n in names])
                    .predict(x, verbose=0)))
    index = {l.name: i for i, l in enumerate(model.layers)}
    layers, prev = [], -1
    for name, label in picks:
        a = outs[name][0]
        here = index[name]
        params = sum(layer_params(l) for l in model.layers[prev + 1:here + 1])   # everything since last pick
        prev = here
        item = {"name": name, "label": label, "shape": list(a.shape), "params": params}
        if a.ndim == 3:
            ch = strongest(a)
            item["channels"] = [int(c) for c in ch]
            item["maps"] = save_jpg(row([colour_tile(a[..., c]) for c in ch]), f"{key}_{name}.jpg")
        elif len(a) != 1000:
            item["maps"] = save_jpg(vector_strip(a, 64), f"{key}_{name}.jpg")
        layers.append(item)
    assert sum(l["params"] for l in layers) == model.count_params(), "block params do not add up"
    preds = outs[picks[-1][0]]
    cam = grad_cam(model, x, cam_layer, int(preds[0].argmax()))
    write_js(key, {"total": model.count_params(), "input": size, "layers": layers, "top5": top5(preds),
                   "cam": save_jpg(overlay(photo, cam), f"{key}_cam.jpg"),
                   "inside": inside["draw"](key, {k: outs[v][0] for k, v in extra.items()}, model)})
    print(top5(preds), "| total params", f"{model.count_params():,}")


def inside_rows(key, acts, order, same_channels=True):
    """One picture row per step inside the block."""
    ch = strongest(acts[order[0]]) if same_channels else None
    out = []
    for step in order:
        a = acts[step]
        c = ch if same_channels else strongest(a)
        out.append({"step": step, "shape": list(a.shape), "channels": [int(i) for i in c],
                    "maps": save_jpg(row([colour_tile(a[..., i]) for i in c]),
                                     f"{key}_inside_{len(out) + 1}.jpg")})
    return out


def run_resnet50():
    from keras.applications import resnet50 as m
    counts = {2: 3, 3: 4, 4: 6, 5: 3}

    def picks(_):
        p = [("conv1_relu", "conv1"), ("pool1_pool", "max pool")]
        p += [(f"conv{s}_block{b}_out", f"stage {s}, block {b}") for s, n in counts.items()
              for b in range(1, n + 1)]
        return p + [("avg_pool", "global average pool"), ("predictions", "softmax")]

    def draw(key, acts, _):
        x, f, y = acts["shortcut x"], acts["F(x)"], acts["output"]
        assert np.allclose(np.maximum(x + f, 0), y, atol=1e-3), "output is not ReLU(F(x) + x)"
        return {"rows": inside_rows(key, acts, ["shortcut x", "F(x)", "output"]),
                "size_x": round(float(np.linalg.norm(x)), 1), "size_f": round(float(np.linalg.norm(f)), 1)}

    run_blocks("resnet50", m, m.ResNet50, 224, picks, "conv5_block3_out",
               {"layers": lambda _: {"shortcut x": "conv3_block3_out", "F(x)": "conv3_block4_3_bn",
                                     "output": "conv3_block4_out"}, "draw": draw})


def run_inceptionv3():
    from keras.applications import inception_v3 as m

    def picks(model):
        relus = [l.name for l in model.layers if l.__class__.__name__ == "Activation"]
        pools = [l.name for l in model.layers if l.__class__.__name__ == "MaxPooling2D"]
        p = [(relus[0], "stem conv 1"), (relus[1], "stem conv 2"), (relus[2], "stem conv 3"),
             (pools[0], "stem pool 1"), (relus[3], "stem conv 4 (1×1)"), (relus[4], "stem conv 5"),
             (pools[1], "stem pool 2")]
        p += [(f"mixed{i}", f"Inception module {i}") for i in range(11)]
        return p + [("avg_pool", "global average pool"), ("predictions", "softmax")]

    def branches(model):
        # The four inputs that mixed0 glues together, in order.
        ins = [t._keras_history.operation.name for t in model.get_layer("mixed0").input]
        return dict(zip(["1×1 branch", "5×5 branch", "3×3 + 3×3 branch", "pool branch"], ins)) | {"joined": "mixed0"}

    def draw(key, acts, _):
        parts = [acts[k] for k in list(acts)[:4]]
        assert np.allclose(np.concatenate(parts, -1), acts["joined"]), "mixed0 is not the 4 branches side by side"
        return {"rows": inside_rows(key, acts, list(acts)[:4], same_channels=False)}

    run_blocks("inceptionv3", m, m.InceptionV3, 299, picks, "mixed10", {"layers": branches, "draw": draw})


def run_mobilenetv2():
    from keras.applications import mobilenet_v2 as m

    def picks(model):
        have = {l.name for l in model.layers}
        p = [("Conv1_relu", "first conv"), ("expanded_conv_project_BN", "block 0")]
        p += [(f"block_{i}_add" if f"block_{i}_add" in have else f"block_{i}_project_BN", f"block {i}")
              for i in range(1, 17)]
        return p + [("out_relu", "last conv 1×1"), ("global_average_pooling2d", "global average pool"),
                    ("predictions", "softmax")]

    def draw(key, acts, model):
        d = {s: layer_params(model.get_layer(n)) for s, n in
             [("expand", "block_3_expand"), ("depthwise", "block_3_depthwise"), ("project", "block_3_project")]}
        return {"rows": inside_rows(key, acts, list(acts), same_channels=False), "params": d}

    run_blocks("mobilenetv2", m, m.MobileNetV2, 224, picks, "out_relu",
               {"layers": lambda _: {"1. expand 1×1": "block_3_expand_relu",
                                     "2. depthwise 3×3": "block_3_depthwise_relu",
                                     "3. project 1×1": "block_3_project_BN"}, "draw": draw})


def run_efficientnetb0():
    from keras.applications import efficientnet as m

    def picks(model):
        have = [l.name for l in model.layers]
        p = [("stem_activation", "stem conv")]
        for b in dict.fromkeys(n[:7] for n in have if n.startswith("block")):
            p.append((f"{b}_add" if f"{b}_add" in have else f"{b}_project_bn", f"block {b[5:7]}"))
        return p + [("top_activation", "last conv 1×1"), ("avg_pool", "global average pool"),
                    ("predictions", "softmax")]

    def draw(key, acts, _):
        before, gate, after = acts["before SE"], acts["SE weights"], acts["after SE"]
        assert np.allclose(before * gate, after, atol=1e-3), "SE output is not input x weights"
        g = gate.reshape(-1)
        order = np.argsort(-g)
        pick = [int(i) for i in list(order[:3]) + list(order[-3:])]     # 3 turned up, 3 turned down
        scale = [np.abs(before[..., i]).max() for i in pick]
        rows = []
        for n, (step, a) in enumerate([("before SE", before), ("after SE", after)], 1):
            tiles = [np.array(Image.fromarray((plt.cm.viridis((np.maximum(a[..., i], 0) / s))[..., :3] * 255)
                                              .astype(np.uint8)).resize((TILE, TILE), Image.NEAREST))
                     for i, s in zip(pick, scale)]
            rows.append({"step": step, "shape": list(a.shape), "channels": pick,
                         "maps": save_jpg(row(tiles), f"{key}_inside_{n}.jpg")})
        return {"rows": rows, "gates": [round(float(g[i]), 3) for i in pick],
                "gate_min": round(float(g.min()), 3), "gate_max": round(float(g.max()), 3)}

    run_blocks("efficientnetb0", m, m.EfficientNetB0, 224, picks, "top_activation",
               {"layers": lambda _: {"before SE": "block4b_activation", "SE weights": "block4b_se_expand",
                                     "after SE": "block4b_se_excite"}, "draw": draw})


# ------------------------------------------------------------------ README figures
def run_figures():
    vgg, tests = read_js("vgg16"), read_js("vgg16_tests")
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2})

    # 1. For each conv layer: the pattern three filters like, and where they fire in the photo.
    convs = [l for l in vgg["layers"] if "conv" in l["name"]]
    fig, axes = plt.subplots(len(convs), 1, figsize=(11, 1.62 * len(convs)), facecolor=SURFACE)
    for ax, l in zip(axes, convs):
        maps = np.array(Image.open(HERE / l["maps"]))
        pats = np.array(Image.open(LAB / f"vgg16_{l['name']}_pattern.jpg"))
        half = 3 * (TILE + 6) - 6
        ax.imshow(np.concatenate([pats[:, :half], np.full((TILE, 40, 3), 252, np.uint8), maps[:, :half]], 1))
        ax.set_ylabel(f"{l['name']}\n{l['shape'][0]}×{l['shape'][1]}×{l['shape'][2]}", rotation=0, ha="right",
                      va="center", fontsize=11, color=INK)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_title("Pattern each filter likes best" + " " * 34 + "Where the same filter fires in the photo",
                      fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(h_pad=0.3)
    fig.savefig(IMG / "vgg16_what_each_layer_sees.jpg", dpi=100, facecolor=SURFACE,
                bbox_inches="tight", pil_kwargs={"quality": 88})
    plt.close(fig)

    # 2. The two tests.
    fig, ax = plt.subplots(figsize=(10, 4.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    xs = range(len(tests["layers"]))
    for key, color, label in [("gray", ORANGE, "colour removed"),
                              ("shuffle", BLUE, "photo cut into 4×4\nblocks and shuffled"),
                              ("mirror", AQUA, "photo mirrored")]:
        ax.plot(xs, tests[key], color=color, lw=2, marker="o", ms=8, mec=SURFACE, mew=1.5)
        ax.text(len(xs) - 0.75, tests[key][-1], f"{label}\n{tests[key][-1]:.0%}", va="center", fontsize=9.5, color=INK)
    ax.set_xticks(list(xs), [n.replace("block", "").replace("_conv", "-") for n in tests["layers"]])
    ax.set_xlabel("VGG16 conv layer (block-layer), shallow to deep")
    ax.set_ylabel("relative change of channel strengths")
    ax.set_ylim(0, 0.82)
    ax.set_xlim(-0.4, len(xs) + 1.6)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.grid(axis="y", color="#e4e3de", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("What does each layer notice?", loc="left", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(IMG / "vgg16_layer_tests.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)

    # 3. Same photo, five networks.
    keys = [("vgg16", "VGG16"), ("resnet50", "ResNet50"), ("inceptionv3", "InceptionV3"),
            ("mobilenetv2", "MobileNetV2"), ("efficientnetb0", "EfficientNetB0")]
    fig, axes = plt.subplots(1, 6, figsize=(15, 3.2), facecolor=SURFACE)
    axes[0].imshow(Image.open(LAB / "photo.jpg"))
    axes[0].set_title("Photo", fontweight="bold")
    for ax, (k, title) in zip(axes[1:], keys):
        d = read_js(k)
        ax.imshow(Image.open(HERE / d["cam"]))
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(f"{d['top5'][0][0]} {d['top5'][0][1] * 100:.1f} %")
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(IMG / "gradcam_five_networks.png", dpi=110, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", *[p.name for p in sorted(IMG.glob("*.*g"))])


PARTS = {"vgg16": run_vgg16, "vgg16_patterns": run_vgg16_patterns, "vgg16_tests": run_vgg16_tests,
         "resnet50": run_resnet50, "inceptionv3": run_inceptionv3, "mobilenetv2": run_mobilenetv2,
         "efficientnetb0": run_efficientnetb0, "figures": run_figures}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in PARTS:
        sys.exit(__doc__)
    start = time.time()
    PARTS[sys.argv[1]](*sys.argv[2:])
    print(f"done in {time.time() - start:.0f} s")
