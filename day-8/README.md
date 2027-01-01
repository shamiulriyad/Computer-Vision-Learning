# Day-8: Data augmentation

One photo of a car can become a hundred training images: mirror it, turn it, zoom, crop, shift, stretch. This page explains **what** augmentation is, **why** it helps, **how every type works**, and **which type to use when**. At the end we measure it: 11 types, the same small CNN, 5 runs each.

> ▶️ **Interactive page:** [Augmentation Lab](https://shamiulriyad.github.io/Computer-Vision-Learning/day-8/augmentation_lab.html) (try every type on a photo) · 📓 **Notebook:** [data_augmentation.ipynb](data_augmentation.ipynb) · ✅ **Number checker:** [verify_day8.py](verify_day8.py) · 📝 **Quick notes:** [learning.txt](learning.txt) · ⬅️ **Previous day:** [Day-7 What each CNN layer sees](../day-7/README.md)

![One photo and 15 augmented versions of it](images/all_types.png)

---

## 1. What is data augmentation?

**Data augmentation makes new training images by changing the ones you already have, without changing the label.** A flipped car is still a car.

```
photo ──► random change ──► new photo ──► CNN
label "car" ──────────────► label "car" (the same)
```

There are two ways to do it:

| | On the fly (usual) | Offline |
|---|---|---|
| How | change each image in memory, just before the network sees it | make the new images once and save them |
| Variety | a new random version in every epoch | always the same copies |
| Disk space | no extra files | grows with every copy |
| Use it when | almost always | the change is too slow to do while training |

On the fly, 1,000 photos stay 1,000 files. But over 50 epochs the network sees up to 50,000 different versions.

## 2. Why use it?

1. **Less overfitting.** With few images, a network can learn them by heart. If every image looks a bit different each time, learning by heart stops working.
2. **It teaches what does *not* matter.** Day 6 showed that a CNN reacts when a digit moves by 1 pixel. Show it moved digits, all with the same label, and it learns to ignore the position.
3. **It is free.** Collecting and labelling photos costs time and money. Changing them does not.
4. **It prepares for real photos**, which are dark, crooked, too close or half hidden.

**What it cannot do:** it adds variety, not new knowledge. If all your photos show red cars from the front, no flip or rotation will show the network the back of a car.

## 3. All types at a glance

| Type | What changes | Imitates | Careful with |
|---|---|---|---|
| **Horizontal flip** | left ↔ right | object facing the other way | text, digits, arrows |
| **Vertical flip** | top ↔ bottom | camera without an "up" (satellite, microscope) | everyday photos |
| **Rotation** | angle | crooked camera | big angles: 6 ↔ 9 |
| **Scaling / zoom** | size, same for both directions | near or far | cutting the object off |
| **Cropping** | which part you see | another framing | crop without the object |
| **Translation** | position | object not in the middle | pushing it out of the picture |
| **Stretching** | width and height separately | another viewing angle | when the shape is the answer |
| **Shear** | the picture leans | sloped handwriting, side view | strong values look unnatural |
| **Brightness, contrast, colour** | pixel values | light, time of day, camera | when colour is the answer |
| **Noise, blur** | pixel values | cheap or moving camera | hiding small details |
| **Random erasing** | a box is covered | object partly hidden | covering the whole object |
| **MixUp, CutMix** | two images and two labels are mixed | (nothing real, but it works) | labels must be mixed too |

The first eight move pixels (**geometric**). The others change their values (**photometric**), or mix images.

---

## 4. The types, one by one

To see what really happens, here is the letter F as 5×5 numbers. Follow the **1**:

![The letter F on a 5x5 grid after a flip, rotation, translation and crop](images/pixel_moves.png)

`w` and `h` are the width and height. `x` counts columns from the left, `y` counts rows **from the top down**.

### Flips

- **Horizontal:** `x' = (w − 1) − x`. The columns are read backwards. In a 480-pixel-wide photo, x = 100 goes to 479 − 100 = **379**.
- **Vertical:** `y' = (h − 1) − y`. The rows are read backwards.

```python
img[:, ::-1]      # horizontal, same as cv2.flip(img, 1)
img[::-1]         # vertical,   same as cv2.flip(img, 0)
```

A horizontal flip is the best first choice for normal photos: no quality is lost and no corners are empty. A vertical flip is only useful when the picture has no natural "up".

### Rotation

Turn around the centre by an angle θ. Plus means counter-clockwise, in OpenCV and in Keras.

```python
M = cv2.getRotationMatrix2D((w / 2, h / 2), 15, 1.0)     # centre, angle, scale
cv2.warpAffine(img, M, (w, h))
```

±10° to ±20° is a good range for photos and handwriting. The corners become empty (see [section 6](#6-empty-corners)).

### Scaling and zoom

Multiply width and height by **the same** number `s`. The object gets bigger or smaller and keeps its shape.

- `s > 1` zooms in: the borders are lost.
- `s < 1` zooms out: an empty frame appears.

### Cropping

Cut out a window, then resize it so that all images in the batch have the same size.

```python
part = img[y:y + ch, x:x + cw]        # rows first, then columns
cv2.resize(part, (w, h))
```

Two famous recipes:

- **AlexNet:** random 224×224 crops from 256×256 images, plus flips. There are 33 × 33 = 1,089 possible positions, 2,178 with the flips. (The paper counts 32 × 32 × 2 = 2,048.)
- **Pad and crop** for small images: add a few empty pixels around the image, then cut the original size at a random place. ResNet did this on CIFAR-10 with 4 pixels.

> Zoom in and crop are close relatives. Zoom in usually keeps the centre, a random crop can take any part.

### Translation

Slide the whole image: `x' = x + tx`, `y' = y + ty`. Positive values go right and **down**.

```python
M = np.float32([[1, 0, tx], [0, 1, ty]])
cv2.warpAffine(img, M, (w, h))
```

### Stretching and shear

- **Stretching** is a zoom with **two different** numbers: `x' = sx · x`, `y' = sy · y`. A circle becomes an ellipse.
- **Shear** pushes each row sideways, more the further it is from the centre: `x' = x + k · y`. A rectangle leans over.

### Colour, noise and erasing

Nothing moves here. Every pixel value `v` is replaced:

| Type | Rule |
|---|---|
| Brightness | `v' = v · b` (or `v + b`) |
| Contrast | `v' = (v − mean) · c + mean` |
| Hue | turn the colour wheel (the H channel of HSV) |
| Noise | `v' = v +` a small random number |
| Blur | average with the neighbours: the blur filter from Day 3 |
| Random erasing | `v' = 127` inside a random box |

> Calculate with `float` and clip to 0..255 at the end. With `uint8`, 250 + 10 becomes **4**.

### Mixing two images

**MixUp** lays one image over another, for example 70 % cat and 30 % dog, and the label becomes 0.7 cat + 0.3 dog. **CutMix** pastes a piece of one image into another and mixes the labels by area. Both are used for large networks. They are the only types here that change the label on purpose.

---

## 5. The maths: one matrix for everything

All geometric types are the same formula. Measure from the centre of the image, `dx = x − cx` and `dy = y − cy`, then:

```
x' = a · dx + b · dy + cx + tx
y' = c · dx + d · dy + cy + ty
```

Take the 480×320 photo with the centre at (240, 160), and a pixel on the bonnet, **(123, 190)**. So `dx = −117` and `dy = 30`.

| Type | a | b | c | d | tx, ty | (123, 190) goes to |
|---|:-:|:-:|:-:|:-:|:-:|---|
| Horizontal flip | −1 | 0 | 0 | 1 | 0, 0 | (357, 190) |
| Vertical flip | 1 | 0 | 0 | −1 | 0, 0 | (123, 130) |
| Rotation +20° | cos θ | sin θ | −sin θ | cos θ | 0, 0 | (140.3, 228.2) |
| Zoom ×1.5 | 1.5 | 0 | 0 | 1.5 | 0, 0 | (64.5, 205) |
| Stretch width ×1.5 | 1.5 | 0 | 0 | 1 | 0, 0 | (64.5, 190) |
| Shear 0.35 | 1 | 0.35 | 0 | 1 | 0, 0 | (133.5, 190) |
| Translation | 1 | 0 | 0 | 1 | 80, 30 | (203, 220) |

**The rotation in full** (cos 20° = 0.940, sin 20° = 0.342):

```
x' =  0.940 · (−117) + 0.342 · 30 + 240 = −109.9 + 10.3 + 240 = 140.3
y' = −0.342 · (−117) + 0.940 · 30 + 160 =   40.0 + 28.2 + 160 = 228.2
```

*The centre is rounded here. Pixel numbers run from 0 to 479, so the exact centre is 239.5. That is why the exact flip rule is `479 − x`.*

**Several changes together** are one matrix too: multiply the matrices. The order matters: shift, then rotate is not the same as rotate, then shift.

**In code it runs backwards.** For every pixel of the *new* image, the computer asks where it comes from. Forwards there would be holes: after a ×1.5 zoom there are more places to fill than pixels to copy.

## 6. Empty corners

After a rotation, shift or zoom out, some places have no pixel. You choose how to fill them (`fill_mode` in Keras, `borderMode` in OpenCV):

![Four ways to fill empty corners: constant, nearest, reflect, wrap](images/fill_modes.png)

For photos, `reflect` is a good default. For digits on black, use `constant` with 0: a mirrored piece of a digit would look like a second digit.

## 7. Which type for which task?

**The one rule: the new image must still deserve the old label.**

![6 turned becomes 9, b flipped becomes d or p, a right arrow becomes a left arrow](images/label_changes.png)

| Task | Good | Avoid |
|---|---|---|
| Everyday photos (cars, animals, food) | horizontal flip, crop, zoom, small rotation, brightness | vertical flip |
| Digits and letters | small rotation, translation, stretch, shear | all flips, rotation by 180° |
| Satellite, microscope | both flips, every angle | strong colour change if the colour is the answer |
| Traffic signs | small rotation, zoom, brightness, blur | horizontal flip |
| Faces | horizontal flip, brightness, small rotation | vertical flip |
| Chest X-ray | small rotation, translation, contrast | horizontal flip (the heart is on the left) |
| Ripe or unripe fruit | flips, rotation, crop | colour change |

**How strong?** Look at ten augmented images. If you would still give every one the same label at once, and each could be a real photo from your task, the strength is fine.

**Boxes and masks must move too.** In object detection the label contains a box. When you flip the image, flip the box: `x1' = w − x2`, `x2' = w − x1`. In segmentation, apply the same change to the mask. Colour changes leave both as they are.

---

## 8. Does it help? We measured it

One small CNN (2 conv layers, 2 max pools, 2 dense layers), only **200 MNIST digits** for training (20 per class), 1,000 training steps, and a test on **10,000 new digits**. We change only the augmentation, and repeat every type 5 times with other random digits and weights.

We test twice: on the normal test digits, and on the same digits after a random turn (±15°), shift (±10 %) and resize (±15 %).

![Scores for 11 augmentation types, and the test loss during training](images/results.png)

| Augmentation | Normal test | Change | Moved test |
|---|---|--:|--:|
| **Rotate + shift + stretch** | 94.0 % (92.9 to 94.6) | +6.5 | 89.2 % |
| Translation ±10 % | 92.2 % (89.6 to 93.1) | +4.7 | 85.5 % |
| Pad 3, crop 28×28 | 91.9 % (89.0 to 92.9) | +4.4 | 86.0 % |
| Rotation ±15° | 90.4 % (89.8 to 91.4) | +2.9 | 60.8 % |
| Stretch ±15 % | 89.3 % (88.1 to 90.5) | +1.8 | 61.6 % |
| Shear ±0.2 | 89.0 % (87.7 to 89.8) | +1.5 | 59.6 % |
| Zoom ±15 % | 88.7 % (87.2 to 89.7) | +1.2 | 60.6 % |
| **No augmentation** | 87.5 % (86.6 to 88.1) |  | 57.4 % |
| Vertical flip | 83.1 % (82.3 to 83.4) | −4.4 | 50.8 % |
| Horizontal flip | 83.0 % (81.9 to 84.5) | −4.5 | 55.7 % |
| Rotation ±180° | 78.9 % (77.7 to 80.7) | −8.6 | 52.2 % |

*Mean of 5 runs. Brackets: lowest and highest run. "Change" compares with no augmentation on the normal test, in percentage points.*

**What we learn from it**

- **The right mix cuts the mistakes in half:** from 12.5 % wrong to 6.0 % wrong, with the same 200 images.
- **Without augmentation the network overfits.** It gets 100 % of its 200 training digits right, but only 87.5 % of new ones. Its test loss is lowest after 100 steps and then climbs to 0.90. With augmentation it goes down and stays low, at 0.30.
- **Shifting helps most.** Translation and pad-and-crop are the best single types. On moved digits they lift the score from 57 % to about 85 %.
- **The wrong type hurts.** Both flips and the ±180° rotation are worse than doing nothing, because they show digits that never appear in the test, and a turned 6 is a 9.
- **Turning a little helps, turning a lot hurts:** ±15° gives +2.9 points, ±180° gives −8.6.

> **Be careful with these numbers.** They belong to this small network and these 200 digits. On car photos, the horizontal flip would be one of the good types. And the moved test uses the same kinds of change as the combined training, so the big jump there is expected: train for what you will meet.

## 9. Augmentation in Keras

```python
import keras
from keras import layers

augment = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(15 / 360),          # a fraction of a full turn: ±15°
    layers.RandomZoom(0.15),                  # one number: zoom, the shape stays
    # layers.RandomZoom(0.15, 0.15),          # two numbers: height and width separately = stretch
    layers.RandomTranslation(0.1, 0.1),       # 10 % of the height, 10 % of the width
    layers.RandomBrightness(0.2),             # expects pixel values 0..255
])

model = keras.Sequential([
    keras.Input((224, 224, 3)),
    augment,                                  # works only during fit()
    layers.Rescaling(1 / 255),
    layers.Conv2D(32, 3, activation="relu"),
    # ... the rest of the CNN
])
```

During `fit()` every image gets new random values. In `evaluate()` and `predict()` these layers do nothing. There is also `RandomContrast`, `RandomShear`, `RandomErasing`, `MixUp`, `CutMix` and `RandAugment` (picks random types for you).

**Three surprises we ran into** (the first two are tested in the notebook):

- **`RandomZoom` has the opposite sign.** −0.3 zooms **in**, +0.3 zooms **out**.
- **`RandomCrop` cuts all images of a batch at the same place**, and it does not simply cut the middle when testing. For a new place per image, use `tf.image.random_crop` in the data pipeline, as [augmentation_experiment.py](augmentation_experiment.py) does.
- **`RandomShear` measures from the top-left corner**, not from the centre, so it also shifts the image.

## 10. Revision

| Question | Answer |
|---|---|
| What is it? | new training images from old ones, same label |
| Main reason | less overfitting, especially with few images |
| Which images? | **training only**, never validation or test |
| When? | on the fly, new random values every epoch |
| Safest type for photos | horizontal flip |
| Zoom or stretch? | zoom: one factor. Stretch: two factors |
| Horizontal flip | `x' = (w − 1) − x` |
| Rotation matrix (y down, + is counter-clockwise) | `[cos θ, sin θ; −sin θ, cos θ]` |
| `RandomRotation(0.1)` | ±36°, a tenth of a full turn |

**Common mistakes**

- Augmenting the validation or test images.
- Making copies **first** and splitting into training and test **afterwards**: versions of the same photo land on both sides, and the test score is too good to be true. Split first.
- Flipping digits, text or traffic signs.
- Flipping the image but not the box.
- Thinking stronger is always better.
- Forgetting to clip after a brightness change.

## Files and how to run them

```bash
pip install opencv-python matplotlib pillow tensorflow "numpy<2.5"
cd day-8
python verify_day8.py               # checks every number on this page (only needs NumPy)
python make_figures.py              # draws the figures
python augmentation_experiment.py   # trains all 55 networks, about 6 minutes on a laptop
```

## Sources

- C. Shorten and T. Khoshgoftaar, [A survey on Image Data Augmentation for Deep Learning](https://doi.org/10.1186/s40537-019-0197-0), 2019
- A. Krizhevsky et al., [ImageNet Classification with Deep CNNs](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) (AlexNet), section 4.1
- K. He et al., [Deep Residual Learning](https://arxiv.org/abs/1512.03385) (pad and crop, section 4.2)
- [Random Erasing](https://arxiv.org/abs/1708.04896) · [MixUp](https://arxiv.org/abs/1710.09412) · [CutMix](https://arxiv.org/abs/1905.04899) · [RandAugment](https://arxiv.org/abs/1909.13719)
- [Keras image augmentation layers](https://keras.io/api/layers/preprocessing_layers/image_augmentation/)
