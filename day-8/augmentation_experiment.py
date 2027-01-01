"""Which augmentation really helps? Train the same small CNN once per type and compare.

    python augmentation_experiment.py

Task:  MNIST digits, but only 200 training images (20 per digit), so overfitting is easy.
Rules: same network, same 200 images, same number of training steps for every type.
       The only thing that changes is the augmentation. 5 seeds each; we report the mean.
Test:  the normal 10,000 test images, and the same images moved, turned and resized.

Writes results.json (used by make_figures.py and verify_day8.py).
Needs tensorflow. The trainings are shared between 3 processes, 2 CPU threads each.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TYPES = ["none", "horizontal_flip", "vertical_flip", "rotation_15", "rotation_180", "zoom",
         "crop", "translation", "stretch", "shear", "combined"]
SEEDS = [0, 1, 2, 3, 4]
PER_CLASS, BATCH, EPOCHS, STEPS = 20, 32, 20, 50          # 20 x 50 = 1,000 training steps
WORKERS = 3
CURVE_IMAGES = 2000                                       # test images used for the loss curve


def augmentation(name):
    """The Keras layers for one augmentation type. They only work during training."""
    from keras import layers
    fill = dict(fill_mode="constant", fill_value=0.0)      # MNIST background is black
    turn = 15 / 360                                        # Keras wants a fraction of a full turn
    return {
        "none": [],
        "horizontal_flip": [layers.RandomFlip("horizontal")],
        "vertical_flip": [layers.RandomFlip("vertical")],
        "rotation_15": [layers.RandomRotation(turn, **fill)],
        "rotation_180": [layers.RandomRotation(0.5, **fill)],
        "zoom": [layers.RandomZoom(0.15, **fill)],                               # same factor both ways
        "crop": [],                                                              # see crop_and_shear()
        "translation": [layers.RandomTranslation(0.1, 0.1, **fill)],
        "stretch": [layers.RandomZoom(0.15, 0.15, **fill)],                      # separate factors
        "shear": [],                                                             # see crop_and_shear()
        "combined": [layers.RandomRotation(turn, **fill), layers.RandomTranslation(0.1, 0.1, **fill),
                     layers.RandomZoom(0.15, 0.15, **fill)],
    }[name]


def crop_and_shear(name):
    """Two types we do per image ourselves, because the Keras layers do something else:
    RandomCrop cuts the whole batch at one place, RandomShear also shifts the image."""
    import tensorflow as tf

    def crop(x, y):                                        # 3 black pixels around, then cut 28x28
        return tf.image.random_crop(tf.pad(x, [[3, 3], [3, 3], [0, 0]]), [28, 28, 1]), y

    def shear(x, y):                                       # lean around the centre
        k = tf.random.uniform([], -0.2, 0.2)
        t = tf.stack([1.0, k, -k * 13.5, 0.0, 1.0, 0.0, 0.0, 0.0])
        return tf.raw_ops.ImageProjectiveTransformV3(
            images=x[None], transforms=t[None], output_shape=[28, 28], fill_value=0.0,
            interpolation="BILINEAR", fill_mode="CONSTANT")[0], y

    return {"crop": crop, "shear": shear}.get(name)


def build(name):
    import keras
    from keras import layers
    model = keras.Sequential([
        keras.Input((28, 28, 1)), *augmentation(name),
        layers.Conv2D(16, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(), layers.Dense(64, activation="relu"), layers.Dense(10, activation="softmax"),
    ])
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def load_data():
    import numpy as np
    import tensorflow as tf
    (x, y), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    return x[..., None], y, x_test[..., None] / np.float32(255), y_test


def small_training_set(y, seed):
    """Indices of PER_CLASS random images of every digit."""
    import numpy as np
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(np.flatnonzero(y == d), PER_CLASS, replace=False) for d in range(10)])


def moved_test_set(x_test):
    """The test images after a random turn, shift and resize: what a messy camera would give."""
    import numpy as np
    import tensorflow as tf
    rng = np.random.default_rng(123)
    n = len(x_test)
    a = np.deg2rad(rng.uniform(-15, 15, n))
    s = rng.uniform(0.85, 1.15, n)
    tx, ty = rng.uniform(-2.8, 2.8, (2, n))
    c = 13.5                                               # centre of a 28x28 image
    cos, sin = np.cos(a) * s, np.sin(a) * s
    t = np.stack([cos, -sin, c - cos * c + sin * c + tx, sin, cos, c - sin * c - cos * c + ty,
                  np.zeros(n), np.zeros(n)], 1).astype("float32")
    return tf.raw_ops.ImageProjectiveTransformV3(
        images=x_test, transforms=t, output_shape=[28, 28], fill_value=0.0,
        interpolation="BILINEAR", fill_mode="CONSTANT").numpy()


def worker(jobs, out_file):
    import keras
    import numpy as np
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    x, y, x_test, y_test = load_data()
    moved = moved_test_set(x_test)
    results = []
    for name, seed in jobs:
        keras.utils.set_random_seed(seed)
        pick = small_training_set(y, seed)
        xs, ys = x[pick] / np.float32(255), y[pick]
        data = tf.data.Dataset.from_tensor_slices((xs, ys)).shuffle(len(xs), seed=seed).repeat()
        if crop_and_shear(name):
            data = data.map(crop_and_shear(name))
        data = data.batch(BATCH).prefetch(2)
        model = build(name)
        curve = name in ("none", "combined")
        history = model.fit(data, epochs=EPOCHS, steps_per_epoch=STEPS, verbose=0,
                            validation_data=(x_test[:CURVE_IMAGES], y_test[:CURVE_IMAGES]) if curve else None,
                            validation_batch_size=1000)
        row = {"type": name, "seed": seed,
               "train": model.evaluate(xs, ys, verbose=0)[1],
               "test": model.evaluate(x_test, y_test, batch_size=1000, verbose=0)[1],
               "moved": model.evaluate(moved, y_test, batch_size=1000, verbose=0)[1]}
        if curve:
            row["val_loss"] = history.history["val_loss"]
            row["val_accuracy"] = history.history["val_accuracy"]
        results.append(row)
        keras.backend.clear_session()
        print(f"{name:<16} seed {seed}: test {row['test']:.4f}  moved {row['moved']:.4f}", flush=True)
    Path(out_file).write_text(json.dumps(results))


def main():
    env = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3"}
    jobs = [(t, s) for s in SEEDS for t in TYPES]
    with tempfile.TemporaryDirectory() as tmp:
        runs = []
        for w in range(WORKERS):
            out = Path(tmp) / f"{w}.json"
            runs.append((out, subprocess.Popen(
                [sys.executable, __file__, "--worker", json.dumps(jobs[w::WORKERS]), str(out)], env=env)))
        while any(p.poll() is None for _, p in runs):      # stop everything if one worker fails
            if any(p.poll() for _, p in runs):
                break
            time.sleep(0.5)
        if any(p.poll() != 0 for _, p in runs):
            for _, p in runs:
                p.kill()
                p.wait()
            sys.exit("a worker failed, see the error above")
        rows = [r for out, _ in runs for r in json.loads(out.read_text())]
    rows.sort(key=lambda r: (TYPES.index(r["type"]), r["seed"]))
    (HERE / "results.json").write_text(json.dumps(
        {"train_images": 10 * PER_CLASS, "steps": EPOCHS * STEPS, "seeds": SEEDS, "runs": rows}, indent=1))

    print(f"\n{'type':<17}{'train':>8}{'test':>8}{'moved':>8}")
    for t in TYPES:
        mine = [r for r in rows if r["type"] == t]
        print(f"{t:<17}" + "".join(f"{100 * sum(r[k] for r in mine) / len(mine):>8.2f}" for k in ("train", "test", "moved")))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(json.loads(sys.argv[2]), sys.argv[3])
    else:
        main()
