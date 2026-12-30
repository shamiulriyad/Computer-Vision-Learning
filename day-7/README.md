# Day-7: What does each CNN layer see?

We open **VGG16** and look at all 16 layers: what each one extracts from a real photo, and which pattern its filters look for. Then we do the same with four other famous networks, each built on a different idea: **ResNet50, InceptionV3, MobileNetV2 and EfficientNetB0**.

> ▶️ **Interactive page:** [CNN Vision Lab](https://shamiulriyad.github.io/Computer-Vision-Learning/day-7/cnn_vision_lab.html) (click through every layer) · 📓 **Notebook:** [cnn_layers_visualized.ipynb](cnn_layers_visualized.ipynb) · ✅ **Number checker:** [verify_day7.py](verify_day7.py) · 📝 **Quick notes:** [learning.txt](learning.txt) · ⬅️ **Previous day:** [Day-6 Pooling, LeNet-5, AlexNet](../Day-6/README.md)

---

## 1. The short answer

| Part of VGG16 | What it extracts | One number sees |
|---|---|---|
| **Block 1** (2 conv) | colours, brightness, simple edges | 3 to 5 pixels |
| **Block 2** (2 conv) | lines, dots, outlines | 10 to 14 pixels |
| **Block 3** (3 conv) | textures: honeycomb, grids, weaves | 24 to 40 pixels |
| **Block 4** (3 conv) | shapes: rings, scales, spirals | 60 to 92 pixels |
| **Block 5** (3 conv) | object parts and their surroundings | 132 to 196 pixels |
| **fc1, fc2** | which parts appear together | the whole photo |
| **predictions** | the answer: 1,000 class probabilities | the whole photo |

Nobody programs this order. It comes out of training, because each layer can only combine what the layer before it found.

## 2. Two ways to look inside

1. **Feature maps:** send a photo through and look at a layer's output. This shows **where** a filter fires.
2. **Favourite pattern** (activation maximisation): start from noise and change the *pixels*, not the weights, until one filter fires as strongly as possible. This shows **what** the filter looks for.

![What each VGG16 layer sees](images/vgg16_what_each_layer_sees.jpg)

*Left: the pattern that three filters of each layer like best. Right: where the same three filters fire in our car photo (yellow = strong). The filters shown are the ones that respond most to this photo.*

Two filters worth finding in the [lab](https://shamiulriyad.github.io/Computer-Vision-Learning/day-7/cnn_vision_lab.html):

- `block5_conv1` **#42** likes something that resembles trees. It fires at the top left, where the palm leaf is.
- `block5_conv2` **#341** has tower-like shapes in its pattern. It fires along the skyline.

> **Careful:** names like "tree filter" are our reading of the picture. The network has no such labels, and many filters respond to several unrelated things.

---

## 3. VGG16, all 16 layers

**Paper:** K. Simonyan and A. Zisserman, [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556), 2014.

One simple rule: every conv is **3×3, stride 1, padding 1** (size stays the same), every pool is **2×2, stride 2** (size halves). The channels double: 64 → 128 → 256 → 512 → 512.

| # | Layer | Output | Parameters | Sees | Zeros* | What it extracts |
|:-:|---|---|---:|---:|---:|---|
| 1 | block1_conv1 | 224×224×64 | 1,792 | 3 px | 49 % | single colours, dark or bright, simple edges |
| 2 | block1_conv2 | 224×224×64 | 36,928 | 5 px | 31 % | cleaner colours and edges |
| | *pool* | 112×112×64 | 0 | | | |
| 3 | block2_conv1 | 112×112×128 | 73,856 | 10 px | 35 % | fine lines and dots in one direction |
| 4 | block2_conv2 | 112×112×128 | 147,584 | 14 px | 53 % | longer lines, borders between two colours |
| | *pool* | 56×56×128 | 0 | | | |
| 5 | block3_conv1 | 56×56×256 | 295,168 | 24 px | 50 % | honeycomb, grids, slanted stripes |
| 6 | block3_conv2 | 56×56×256 | 590,080 | 32 px | 51 % | weaves, coloured dots |
| 7 | block3_conv3 | 56×56×256 | 590,080 | 40 px | 69 % | the most complex textures |
| | *pool* | 28×28×256 | 0 | | | |
| 8 | block4_conv1 | 28×28×512 | 1,180,160 | 60 px | 66 % | rings, stars, hooks |
| 9 | block4_conv2 | 28×28×512 | 2,359,808 | 76 px | 71 % | scales, spirals, curved rows |
| 10 | block4_conv3 | 28×28×512 | 2,359,808 | 92 px | 86 % | large woven and wavy shapes |
| | *pool* | 14×14×512 | 0 | | | |
| 11 | block5_conv1 | 14×14×512 | 2,359,808 | 132 px | 78 % | object parts: tree-like, eye-like shapes |
| 12 | block5_conv2 | 14×14×512 | 2,359,808 | 164 px | 80 % | parts with surroundings: towers, eyes in skin |
| 13 | block5_conv3 | 14×14×512 | 2,359,808 | 196 px | 95 % | the most selective evidence |
| | *pool* | 7×7×512 | 0 | | | |
| 14 | fc1 | 4,096 | **102,764,544** | all | 81 % | combinations of parts |
| 15 | fc2 | 4,096 | 16,781,312 | all | 78 % | combinations of combinations |
| 16 | predictions | 1,000 | 4,097,000 | all | | class probabilities (softmax) |
| | **Total** | | **138,357,544** | | | |

\* *Share of outputs that are exactly 0 for our photo. Deep filters are picky: in `block5_conv3` only 5 % of the values are not 0.*

**Formulas**

```
conv parameters   = (3 · 3 · C_in + 1) · filters          block1_conv1: (3·3·3 + 1) · 64 = 1,792
dense parameters  = n_in · n_out + n_out                  fc1: 25,088 · 4,096 + 4,096 = 102,764,544
receptive field   : each 3×3 conv adds 2 · jump, each 2×2 pool adds 1 · jump and then doubles the jump
                    (jump = 1 at the start)               conv 3, conv 5, pool 6, conv 10, conv 14, …
```

**Why only 3×3 filters?** Three 3×3 convs in a row see 7×7 pixels, like one 7×7 conv, but need 27·C² weights instead of 49·C² (**45 % fewer**) and add two extra ReLUs.

**Where the cost is:** 89 % of the parameters are in the 3 dense layers (74 % in `fc1` alone), but 99 % of the 15.47 billion multiply-adds are in the conv layers.

### Testing "early = local, deep = whole object"

We changed photos in one way at a time and measured how much each layer's channel strengths change (0 % = the layer did not notice). Average over the photos in `Day-2/data`.

![What does each layer notice](images/vgg16_layer_tests.png)

| Change to the photo | first conv layer | last conv layer |
|---|---:|---:|
| cut into 4×4 blocks and shuffled | 4 % | **73 %** |
| mirrored left to right | 2 % | 20 % |
| colour removed | 37 % | 48 % |

- **Shuffled:** the first layer hardly notices. The colours and edges are still there, only elsewhere. The last layer changes a lot, because whole objects are broken.
- **Mirrored:** a mirrored car is still a car, so even the last layer changes much less.
- **Colour removed:** matters at every depth, with no clear trend.

This is a small test (7 photos, 6 for the colour test), and cutting a photo also creates new edges at the cuts. It supports the idea; it does not prove it.

---

## 4. Four other networks, four other ideas

### ResNet50 (2015): add the input back

**Paper:** He, Zhang, Ren, Sun, [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).

```
VGG block:     output = F(x)
ResNet block:  output = ReLU(F(x) + x)          ← the shortcut
```

The block only has to learn the **change**. If a block is not needed, `F(x) = 0` passes the input on. Gradients also travel back through the shortcut, which is what makes 50 or even 152 layers trainable.

- **What you see:** neighbouring blocks have very similar feature maps, because each one only makes a small change.
- **Bottleneck:** 1×1 (shrink) → 3×3 → 1×1 (grow). At 512 channels that is 278,528 weights, against 4,718,592 for two plain 3×3 convs (**17× fewer**).
- **Layer count:** 1 + (3 + 4 + 6 + 3) · 3 + 1 = **50**.

| Stage | Output | Extracts |
|---|---|---|
| conv1 + pool | 56×56×64 | colours, edges (one 7×7 conv) |
| stage 2 (3 blocks) | 56×56×256 | outlines, simple texture |
| stage 3 (4 blocks) | 28×28×512 | textures, small parts |
| stage 4 (6 blocks) | 14×14×1024 | larger parts |
| stage 5 (3 blocks) | 7×7×2048 | whole-object evidence |

### InceptionV3 (2015): several filter sizes at once

**Paper:** Szegedy et al., [Rethinking the Inception Architecture for Computer Vision](https://arxiv.org/abs/1512.00567).

Is a feature small or large? Inception does not choose. Four paths look at the same input, and the results are **stacked**:

```
            ┌─ 1×1 ───────────── 64 ┐
input ──────┼─ 1×1 → 5×5 ─────── 64 ┼──► 64 + 64 + 96 + 32 = 256 channels
35×35×192   ├─ 1×1 → 3×3 → 3×3 ─ 96 ┤
            └─ pool → 1×1 ────── 32 ┘
```

- **1×1 first** makes it cheap: a 5×5 conv on 192 channels needs 307,200 weights; shrinking to 48 channels first needs 86,016 (**3.6× fewer**).
- Later modules split 7×7 into **1×7 + 7×1**: 14 weights instead of 49 per channel pair.
- **What you see:** the 1×1 path keeps the picture, the 5×5 and 3×3 paths find texture, the pooling path is smooth.

### MobileNetV2 (2018): split the convolution

**Paper:** Sandler et al., [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381).

A normal conv looks at space **and** mixes channels in one step. MobileNet does it in two cheap steps:

| 144 → 144 channels | Weights |
|---|---:|
| normal 3×3 conv | 186,624 |
| depthwise 3×3 (one filter per channel) + 1×1 | 1,296 + 20,736 = 22,032 (**8.5× fewer**) |

Each block goes **narrow → wide → narrow**: expand with 1×1, filter with depthwise 3×3, project back with 1×1. Blocks with equal input and output shape also have a ResNet-style shortcut.

### EfficientNetB0 (2019): channel attention and balanced scaling

**Paper:** Tan and Le, [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://arxiv.org/abs/1905.11946).

- **Squeeze-and-excitation:** each channel gets a weight between 0 and 1, computed from the photo, and is multiplied by it. For our photo the weights in block 4b go from **0.978** (kept) to **0.001** (switched off).
- **Compound scaling:** to go from B0 to bigger versions, depth, width and image size grow together (1.2, 1.1 and 1.15 per step), instead of only adding layers.

---

## 5. Same photo, five networks

![Grad-CAM of five networks](images/gradcam_five_networks.png)

**Grad-CAM** ([paper](https://arxiv.org/abs/1610.02391)) shows which area pushed the winning class up. All five look at the car and not at the skyline, but at different parts of it.

| Network | Parameters | vs VGG16 | Top-1 on ImageNet | Our photo: sports car | Main idea |
|---|---:|---:|---:|---:|---|
| VGG16 | 138,357,544 | 1× | 71.3 % | 94.9 % | small 3×3 filters, deep |
| ResNet50 | 25,636,712 | 5.4× smaller | 74.9 % | 97.3 % | `F(x) + x` |
| InceptionV3 | 23,851,784 | 5.8× smaller | 77.9 % | 82.8 % | filter sizes in parallel |
| MobileNetV2 | 3,538,984 | 39× smaller | 71.3 % | 90.9 % | depthwise + 1×1 |
| EfficientNetB0 | 5,330,571 | 26× smaller | 77.1 % | 90.4 % | channel attention, scaling |

The accuracy column is from the [Keras Applications table](https://keras.io/api/applications/). One photo says nothing about which network is better; use that column. MobileNetV2 matches VGG16 with 39× fewer parameters: a good idea beats a big network.

**What all five share:** the maps get smaller and more numerous, and the content goes from edges to textures to parts to objects. The four newer ones replace VGG's huge `fc1` with **global average pooling** (Day-6), which has no parameters.

---

## 6. Run it yourself

```bash
pip install tensorflow matplotlib pillow "numpy<2.5"

cd day-7
python verify_day7.py                 # 49 checks, plain Python, no TensorFlow needed
python make_figures.py                # lists the parts; run them one at a time
```

To use **your own photo**, change `PHOTO` at the top of the notebook. The first run downloads the weights: about 550 MB for VGG16, 14 to 100 MB for the others.

| Test | Where |
|---|---|
| hand-calculated size and parameters = the real network, all 16 layers | notebook 1 |
| every filter responds more to its own pattern than to noise | notebook 3, `make_figures.py` |
| ResNet: output = ReLU(F(x) + x) | notebook 6 |
| Inception: module output = the four paths stacked | notebook 7 |
| MobileNet: depthwise layer has 1,296 weights | notebook 8 |
| EfficientNet: SE output = input × weight | notebook 9 |

**Two problems we hit, both already handled in the code:**

- **TensorFlow 2.22 does not start with NumPy 2.6** (`AttributeError: … _tf_api_names`). Install `"numpy<2.5"`.
- **One photo took minutes** on an AMD Ryzen laptop with TensorFlow's oneDNN switched on: over 14 s for a single layer, 0.02 s with it off. The code sets `TF_ENABLE_ONEDNN_OPTS=0`.

## 7. Revision

| Question | Answer |
|---|---|
| Why "16"? | 13 conv + 3 dense layers with weights; the 5 pools have none |
| Early layers | colours, edges; large maps; few zeros |
| Deep layers | parts, objects; small maps; mostly zeros |
| VGG | 3×3 conv, repeated |
| ResNet | adds: `F(x) + x`, channel count stays |
| Inception | stacks: 64 + 64 + 96 + 32 = 256 channels |
| MobileNet | depthwise + pointwise |
| EfficientNet | squeeze-and-excitation + compound scaling |

**Common mistakes**

- Counting the pooling layers in "VGG16".
- Expecting deep feature maps to look like the photo. They say *what was found where*, not how it looked.
- Comparing the brightness of two feature maps in the pictures: each map has its own colour scale.
- Mixing up **add** (ResNet) and **concatenate** (Inception).
- Forgetting `preprocess_input`: VGG and ResNet expect BGR with the mean removed, Inception and MobileNet expect −1 to 1.

## Sources

- Papers: [VGG](https://arxiv.org/abs/1409.1556) · [ResNet](https://arxiv.org/abs/1512.03385) · [InceptionV3](https://arxiv.org/abs/1512.00567) · [MobileNetV2](https://arxiv.org/abs/1801.04381) · [EfficientNet](https://arxiv.org/abs/1905.11946) · [Grad-CAM](https://arxiv.org/abs/1610.02391)
- M. Zeiler and R. Fergus, [Visualizing and Understanding Convolutional Networks](https://arxiv.org/abs/1311.2901), the classic paper on looking inside a CNN
- [Keras Applications](https://keras.io/api/applications/): pretrained models, sizes and accuracy
