# Day-6: Pooling, LeNet-5 and AlexNet

Why a CNN needs **pooling** after its convolution layers, how every kind of pooling works, and how pooling fits into the two classic architectures: **LeNet-5** (1998) and **AlexNet** (2012). Every shape and parameter count below is worked out by hand and then checked by code.

> 📓 **Notebook:** [pooling_lenet_alexnet.ipynb](pooling_lenet_alexnet.ipynb) · ✅ **Number checker:** [verify_day6.py](verify_day6.py) · 📝 **Quick notes:** [learning.txt](learning.txt) · ⬅️ **Previous day:** [Day-5 Padding & Strides](../Day-5/README.md)

```
input ──► convolution (filters) ──► feature maps ──► ReLU ──► POOLING ──► next conv … ──► flatten ──► dense ──► softmax
```

A pooling layer usually comes **right after a convolution layer** (after its activation).

| Symbol | Meaning |
|:---:|---|
| `n` | input size (height or width) |
| `f` | filter or pooling window size |
| `p` | padding |
| `s` | stride |
| `C` | number of channels (feature maps) |

---

## 1. Two problems with convolution alone

### Problem 1: memory

Take one colour photo of **228 × 228 × 3** and one conv layer with **100 filters of 3 × 3** (no padding, stride 1).

```
output size  = (228 − 3) / 1 + 1 = 226        →  feature maps: 226 × 226 × 100
numbers      = 226 × 226 × 100 = 5,107,600
memory       = 5,107,600 × 32 bits (4 bytes) = 20,430,400 bytes ≈ 19.5 MiB   for ONE image
```

> **Careful:** it is `226 × 226 × 100`, not `226 × 226 × 3 × 100`. Each filter is 3 × 3 × **3**: it already covers all three colour channels and adds them into **one** number per position. 100 filters → 100 maps. The extra `× 3` would give 58.5 MiB, three times too much.

How it grows (float32, one conv layer only):

| Images | Conv output 226×226×100 | After 2×2 max pooling 113×113×100 |
|---:|---:|---:|
| 1 | 19.48 MiB | 4.87 MiB |
| 100 | 1.90 GiB | 487 MiB |
| 1,000 | **19.03 GiB** | **4.76 GiB** |

During training it is worse: the outputs of **every** layer for **every** image in the batch are kept for backpropagation. Pooling keeps **¼** of the numbers, so the next layers store and compute 4× less.

### Problem 2: translation variance

Convolution is **translation-equivariant**: move the object one pixel and its feature map moves one pixel. The values are the same but in **different positions**, and the `Flatten → Dense` layers after it see a completely different vector. The network is sensitive to the *exact position* of a feature, which is called **translation variance**. A cat is a cat whether it sits a few pixels to the left or right.

Pooling summarises a small area, so a small shift often gives the same pooled value. The notebook measures this on 1,000 MNIST digits (mean relative change of the features after shifting the digit right):

| Shift | Conv feature map | After 2×2 max pool | After global max pool |
|:---:|---:|---:|---:|
| 0 px | 0.000 | 0.000 | 0.000 |
| 1 px | 0.850 | **0.626** | **0.000** |
| 2 px | 1.273 | 1.014 | 0.000 |
| 4 px | 1.363 | 1.304 | 0.004 |

2×2 pooling gives **local** invariance: it absorbs shifts smaller than its window. Stacking several pooling layers widens it. **Global** pooling hardly reacts to position at all, because it throws the position away.

## 2. What pooling does

1. **Downsamples**: a 2×2 window with stride 2 **halves** height and width (¼ of the numbers).
2. **Keeps the dominant feature**: max pooling keeps the strongest response (the clearest edge) in each window.
3. **Adds small translation invariance** (Problem 2).
4. **Has no parameters**: nothing to learn, only a fixed rule (max or mean).
5. **Works on each channel separately**: depth does not change. `26×26×32 → 13×13×32`.
6. **Makes the next layers see a larger area** (bigger receptive field), as a stride did in Day-5.

## 3. How pooling works

Slide a window over each feature map, exactly like a filter, but instead of multiply-and-add, take the **max** (or the **mean**). The size uses the same formula as convolution (usually with `p = 0`):

```
Output = ⌊(n + 2p − f) / s⌋ + 1         2×2 window, stride 2:  ⌊(26 − 2) / 2⌋ + 1 = 13
```

Standard choice: **`f = 2`, `s = 2`, max pooling**. AlexNet used `f = 3`, `s = 2` (**overlapping** pooling: the window is larger than the stride, so neighbouring windows share a row).

![Pooling types](images/pooling_types.png)

Worked example on the 4×4 input above:

| Window | Values | Max | Average |
|---|---|:---:|:---:|
| top-left | 1, 3, 4, 6 | **6** | 3.5 |
| top-right | 2, 1, 5, 0 | **5** | 2 |
| bottom-left | 3, 1, 0, 2 | **3** | 1.5 |
| bottom-right | 1, 2, 4, 8 | **8** | 3.75 |

Global max = **8**. Global average = 43 / 16 = **2.6875**.

## 4. Types of pooling

| Type | Keeps | Output for H×W×C | Where it is used |
|---|---|---|---|
| **Max pooling** | the largest value in each window | `⌊(H−f)/s⌋+1 × ⌊(W−f)/s⌋+1 × C` | the standard choice inside CNNs (AlexNet, VGG) |
| **Average pooling** | the mean of each window | same | LeNet-5; smoother, can blur strong features |
| **Global max pooling** | the largest value of the whole map | `1 × 1 × C` → `C` numbers | "is this feature anywhere in the image?" |
| **Global average pooling** | the mean of the whole map | `1 × 1 × C` → `C` numbers | end of modern CNNs (GoogLeNet, ResNet) instead of `Flatten` |

Why **max** is usually preferred inside a CNN: after ReLU, a large value means "the feature is here". Max keeps that signal sharp; average mixes it with the weak values around it.

Why **global average** at the end: AlexNet's `Flatten` gives 6 × 6 × 256 = 9,216 numbers, and FC6 needs **37.8 M** weights for them. Global average pooling gives 256 numbers instead, so the next Dense layer is about 36× smaller.

## 5. Pooling in Keras

```python
from keras import layers

layers.MaxPooling2D(pool_size=(2, 2), strides=2)        # 26×26×32 → 13×13×32
layers.AveragePooling2D(pool_size=(2, 2), strides=2)    # same size, mean instead of max
layers.MaxPooling2D(pool_size=(3, 3), strides=2)        # overlapping (AlexNet)
layers.GlobalMaxPooling2D()                             # 13×13×32 → 32
layers.GlobalAveragePooling2D()                         # 13×13×32 → 32
```

`strides` defaults to `pool_size`, so `MaxPooling2D(2)` already means 2×2 with stride 2.

**Effect on the Day-5 model** (three `Conv2D(32, 3×3, padding='same')` → `Flatten` → `Dense(128)` → `Dense(10)` on MNIST):

| Model | Flatten size | Dense(128) params | **Total params** |
|---|---:|---:|---:|
| no pooling (Day-5) | 28·28·32 = 25,088 | 3,211,392 | **3,231,498** |
| `MaxPooling2D(2)` after each conv | 3·3·32 = 288 | 36,992 | **57,098** |

Same conv layers, **57× fewer parameters**. The spatial size goes 28 → 14 → 7 → 3.

---

## 6. LeNet-5 (1998)

**Paper:** Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, *Gradient-Based Learning Applied to Document Recognition*, Proceedings of the IEEE, vol. 86, no. 11, pp. 2278–2324, 1998. **[doi:10.1109/5.726791](https://doi.org/10.1109/5.726791)**

Built to read handwritten digits (cheques, postcodes). It set the pattern every CNN still follows: **conv → pool → conv → pool → fully connected**. The maps get **smaller** (32 → 28 → 14 → 10 → 5) and **more numerous** (1 → 6 → 16) as you go deeper.

![LeNet-5 architecture](images/lenet5_architecture.png)

*Redrawn after Figure 2 of the paper. Layers are named by type: **C** = convolution, **S** = subsampling (pooling), **F** = fully connected.*

### How many layers?

The paper says LeNet-5 has **7 layers, not counting the input**: C1, S2, C3, S4, C5, F6 and the output. The **"5"** is the version number in LeCun's LeNet series. A common way to remember it is the **5 layers with weights in the modern version**: C1, C3, C5, F6 and the output (the pooling layers have no weights).

### Step by step

| Layer | Operation | Size calculation | Output | Params (modern) | Params (paper) |
|---|---|---|---|---:|---:|
| Input | 28×28 digit padded by 2 | | 32×32×1 | | |
| **C1** | conv 5×5, 6 filters | (32 − 5)/1 + 1 = 28 | 28×28×6 | (5·5·1 + 1)·6 = **156** | 156 |
| **S2** | pool 2×2, stride 2 | (28 − 2)/2 + 1 = 14 | 14×14×6 | 0 | 12 |
| **C3** | conv 5×5, 16 filters | (14 − 5)/1 + 1 = 10 | 10×10×16 | (5·5·6 + 1)·16 = **2,416** | 1,516 |
| **S4** | pool 2×2, stride 2 | (10 − 2)/2 + 1 = 5 | 5×5×16 | 0 | 32 |
| **C5** | conv 5×5, 120 filters | (5 − 5)/1 + 1 = 1 | 1×1×120 | (5·5·16 + 1)·120 = **48,120** | 48,120 |
| **F6** | fully connected | 120·84 + 84 | 84 | **10,164** | 10,164 |
| **Output** | fully connected, 10 classes | 84·10 + 10 | 10 | **850** | 840 |
| | | | | **61,706** | **60,840** |

**Why the paper's numbers differ:**

- **S2/S4** were not plain pooling. Each unit added its 4 inputs, multiplied by **one trainable coefficient**, added **one trainable bias** and applied a sigmoid: 2 parameters per map (6 × 2 = 12, 16 × 2 = 32).
- **C3** was *not* connected to all 6 S2 maps. A connection table linked 6 of its maps to 3 S2 maps, 9 to 4 S2 maps and 1 to all 6. This cut computation and forced the maps to learn different features: `6·(75+1) + 9·(100+1) + 1·(150+1) = 1,516`.
- **C5** is a convolution, but on a 5×5 input with a 5×5 filter it fits exactly once, so it acts like a fully connected layer.
- The activation was a scaled **tanh** (`1.7159 · tanh(2x/3)`), and the output used **RBF units** (distance to a stored 84-number pattern for each digit; 84 × 10 = 840 weights) instead of softmax.

**Result in the notebook:** the modern Keras LeNet-5 trains in about 30 s on a laptop CPU and gets **98.12 % on the 10,000 MNIST test images** after 5 epochs.

---

## 7. AlexNet (2012)

**Paper:** A. Krizhevsky, I. Sutskever and G. E. Hinton, *ImageNet Classification with Deep Convolutional Neural Networks*, Advances in Neural Information Processing Systems 25 (NeurIPS 2012). **[Paper page](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)**

Won the ImageNet challenge (ILSVRC-2012) with a **top-5 error of 15.3 %**, against 26.2 % for the second-best entry. That gap is what started the deep-learning era in computer vision.

![AlexNet architecture](images/alexnet_architecture.png)

### What was new compared with LeNet-5

| Idea | What it does |
|---|---|
| **ReLU** `max(0, x)` instead of tanh | trains several times faster (the paper: 6× faster to 25 % error on CIFAR-10) and does not saturate |
| **Overlapping max pooling** 3×3, stride 2 | slightly lower error than 2×2/2 (top-1 −0.4 %, top-5 −0.3 %) and less overfitting |
| **Dropout 0.5** in FC6 and FC7 | randomly switches off half the neurons during training, a strong defence against overfitting |
| **Data augmentation** | random 224×224 crops, horizontal flips, colour (PCA) changes |
| **Local response normalisation (LRN)** | neighbouring channels compete; used after conv1 and conv2 (later networks dropped it) |
| **Two GPUs** (GTX 580, 3 GB each) | the network was split in half; training took 5–6 days on 1.2 million images |

### The 224 vs 227 puzzle

The paper says the input is 224 × 224 × 3. But conv1 (11 × 11, stride 4, no padding) then gives `(224 − 11)/4 + 1 = 54.25`, not a whole number. With **227 × 227** it works: `(227 − 11)/4 + 1 = 55`. Implementations use 227 (or 224 with 2 pixels of padding).

### Step by step (single-stream version)

| Layer | Operation | Size calculation | Output | Parameters |
|---|---|---|---|---:|
| Input | | | 227×227×3 | |
| **Conv1** | 96 filters 11×11, stride 4, ReLU | (227 − 11)/4 + 1 = 55 | 55×55×96 | (11·11·3 + 1)·96 = **34,944** |
| LRN + **Pool1** | max 3×3, stride 2 | ⌊(55 − 3)/2⌋ + 1 = 27 | 27×27×96 | 0 |
| **Conv2** | 256 filters 5×5, pad 2, ReLU | (27 + 4 − 5)/1 + 1 = 27 | 27×27×256 | (5·5·96 + 1)·256 = **614,656** |
| LRN + **Pool2** | max 3×3, stride 2 | ⌊(27 − 3)/2⌋ + 1 = 13 | 13×13×256 | 0 |
| **Conv3** | 384 filters 3×3, pad 1, ReLU | (13 + 2 − 3)/1 + 1 = 13 | 13×13×384 | (3·3·256 + 1)·384 = **885,120** |
| **Conv4** | 384 filters 3×3, pad 1, ReLU | 13 | 13×13×384 | (3·3·384 + 1)·384 = **1,327,488** |
| **Conv5** | 256 filters 3×3, pad 1, ReLU | 13 | 13×13×256 | (3·3·384 + 1)·256 = **884,992** |
| **Pool3** | max 3×3, stride 2 | ⌊(13 − 3)/2⌋ + 1 = 6 | 6×6×256 | 0 |
| Flatten | | 6·6·256 | 9,216 | 0 |
| **FC6** | dense + ReLU + dropout | 9,216·4,096 + 4,096 | 4,096 | **37,752,832** |
| **FC7** | dense + ReLU + dropout | 4,096·4,096 + 4,096 | 4,096 | **16,781,312** |
| **FC8** | dense + softmax | 4,096·1,000 + 1,000 | 1,000 | **4,097,000** |
| | | | | **62,378,344** |

**Why the paper says "60 million":** on two GPUs, conv2, conv4 and conv5 only see the half of the previous layer on their own GPU (Keras: `groups=2`). That halves their weights (614,656 → 307,456; 1,327,488 → 663,936; 884,992 → 442,624) and gives **60,965,224 ≈ 61 M**.

### Where the parameters, the work and the memory are

| | Where most of it is | Number |
|---|---|---|
| **Parameters** | FC6–FC8 | 58.6 M of 62.4 M = **94 %** (FC6 alone is 60.5 %) |
| **Computation** (multiply-adds) | conv layers | 1.08 G of 1.14 G = **95 %** (conv2 alone: 448 M) |
| **Memory** (feature maps) | the early layers | conv1 output 55×55×96 = 290,400 numbers = 1.11 MiB per image |

Multiply-adds for a conv layer = `out_h · out_w · filters · f · f · C_in`. For conv1: `55 · 55 · 96 · 11 · 11 · 3 = 105,415,200`.

This is the design lesson later networks learned: replace the huge `Flatten → Dense` with **global average pooling** (fewer parameters), and pool early (less memory).

---

## 8. LeNet-5 vs AlexNet

| | LeNet-5 (1998) | AlexNet (2012) |
|---|---|---|
| Task | 10 handwritten digits | 1,000 ImageNet classes |
| Input | 32×32×1 | 227×227×3 |
| Conv layers | 3 (C1, C3, C5) | 5 |
| Pooling | 2×2 average (trainable), stride 2 | 3×3 max, stride 2 (overlapping) |
| Activation | tanh | ReLU |
| Regularisation | none | dropout, data augmentation |
| Parameters | ≈ 60 K | ≈ 60 M (**1,000× more**) |
| Multiply-adds per image | 0.42 M | 1,135 M (**2,700× more**) |
| Hardware | CPU | 2 GPUs |

Same recipe, much larger scale. What changed in 14 years was data (ImageNet), hardware (GPUs) and a few training tricks.

---

## 9. The notebook and how it is tested

[pooling_lenet_alexnet.ipynb](pooling_lenet_alexnet.ipynb) runs top to bottom in about a minute on a laptop CPU. Every claim is checked with `assert`:

| Section | Test |
|---|---|
| Memory | the hand-calculated bytes equal the bytes of a real Keras `Conv2D` / `MaxPooling2D` output (20,430,400 and 5,107,600) |
| Translation | no shift → no change; 2×2 pooling changes less than the conv map; global max does not change for a 1-px shift |
| Pooling by hand | our NumPy `pool2d` and `global_pool` equal Keras' `MaxPooling2D`, `AveragePooling2D`, `GlobalMaxPooling2D`, `GlobalAveragePooling2D` on 5 shapes; all have 0 parameters |
| Day-5 + pooling | 3,231,498 → 57,098 parameters |
| LeNet-5 | every Keras output shape and parameter count equals the hand calculation; **test accuracy > 97 %** on unseen data (got 98.12 %) |
| AlexNet | every shape and parameter count equals the hand calculation (62,378,344; 60,965,224 with `groups=2`); a real 227×227 photo goes through and every intermediate shape is checked |

[verify_day6.py](verify_day6.py) checks **every number in this README** with NumPy only (63 checks, no TensorFlow needed):

```bash
cd Day-6
python verify_day6.py          # prints PASS/FAIL per check, exits 1 if anything fails
python make_figures.py         # redraws the three diagrams in images/
```

### Running the notebook

```bash
pip install tensorflow matplotlib
```

Or open it in [Google Colab](https://colab.research.google.com/), where both are installed. MNIST and the sample photo download automatically.

---

## 10. Revision

| | Formula / fact |
|---|---|
| Pooling output size | `⌊(n − f) / s⌋ + 1` (same as conv with `p = 0`) |
| 2×2, stride 2 | halves H and W, keeps C, ¼ of the numbers |
| Pooling parameters | **0** |
| Conv parameters | `(f · f · C_in + 1) · filters` |
| Dense parameters | `n_in · n_out + n_out` |
| Feature-map memory | `H · W · C · 4 bytes` (float32) |
| Conv multiply-adds | `out_h · out_w · filters · f · f · C_in` |
| LeNet-5 | 32×32 → C1 28×28×6 → S2 14×14×6 → C3 10×10×16 → S4 5×5×16 → C5 120 → F6 84 → 10 |
| AlexNet | 227×227×3 → 55×55×96 → 27 → 27×27×256 → 13 → 13×13×384 → 13×13×384 → 13×13×256 → 6×6×256 → 4096 → 4096 → 1000 |

**Common mistakes**

- Multiplying by the input channels again in the memory calculation (`226·226·3·100`): each filter already sums over the 3 channels.
- Thinking pooling reduces the **number of channels**: it only shrinks height and width.
- Thinking pooling has weights: it has none (except LeNet-5's original subsampling layers).
- Using 224 in the AlexNet conv1 formula: you get 54.25. Use 227.
- Saying LeNet-5 has 5 layers because of its name: the paper counts 7 (5 of them have weights in the modern version).
- Expecting 2×2 pooling to make a CNN fully shift-invariant: it only absorbs shifts smaller than its window.

## Sources

- Y. LeCun et al., [Gradient-Based Learning Applied to Document Recognition](https://doi.org/10.1109/5.726791), Proc. IEEE, 1998 (LeNet-5)
- A. Krizhevsky, I. Sutskever, G. E. Hinton, [ImageNet Classification with Deep Convolutional Neural Networks](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html), NeurIPS 2012 (AlexNet)
- [Dive into Deep Learning §7.5: Pooling](https://d2l.ai/chapter_convolutional-neural-networks/pooling.html), [§7.6: LeNet](https://d2l.ai/chapter_convolutional-neural-networks/lenet.html), [§8.1: AlexNet](https://d2l.ai/chapter_convolutional-modern/alexnet.html)
- [Stanford CS231n: Convolutional Networks](https://cs231n.github.io/convolutional-networks/) (pooling layer, layer sizing)
- [Keras pooling layers documentation](https://keras.io/api/layers/pooling_layers/)
