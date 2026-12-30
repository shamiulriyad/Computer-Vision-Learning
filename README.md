<div align="center">

# Computer Vision Learning

**Learning computer vision one day at a time: from reading images with OpenCV to the maths inside a CNN.**

<a href="https://shamiulriyad.github.io/Computer-Vision-Learning/"><img src="https://img.shields.io/badge/Live_Website-Visit-4357e6?style=for-the-badge&logo=githubpages&logoColor=white" alt="Live website"></a>
<a href="https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html"><img src="https://img.shields.io/badge/Convolution_Lab-Try_it_live-ffb534?style=for-the-badge&logo=html5&logoColor=black" alt="Convolution Lab: try it live"></a>
<a href="https://shamiulriyad.github.io/Computer-Vision-Learning/Day-5/padding_stride_lab.html"><img src="https://img.shields.io/badge/Padding_%26_Stride_Lab-Try_it_live-e59400?style=for-the-badge&logo=html5&logoColor=white" alt="Padding and Stride Lab: try it live"></a>
<a href="https://shamiulriyad.github.io/Computer-Vision-Learning/day-7/cnn_vision_lab.html"><img src="https://img.shields.io/badge/New-CNN_Vision_Lab-0891b2?style=for-the-badge&logo=html5&logoColor=white" alt="New: CNN Vision Lab, see what every layer extracts"></a>

<img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11">
<img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV">
<img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy">
<img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter">
<img src="https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white" alt="Keras">
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e?style=flat-square" alt="MIT licence"></a>

</div>

---

## 🔗 Quick links

| | Where | What you get |
|---|---|---|
| 🌐 | **[Website](https://shamiulriyad.github.io/Computer-Vision-Learning/)** | Homepage with every day of the journey |
| ▶️ | **[Convolution Lab (live)](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html)** | Interactive page: watch a filter slide, then practise by hand |
| 🧪 | **[Padding & Stride Lab (live)](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-5/padding_stride_lab.html)** | Animated padding and stride, calculator, network planner, practice |
| 🆕 | **[CNN Vision Lab (live)](https://shamiulriyad.github.io/Computer-Vision-Learning/day-7/cnn_vision_lab.html)** | Click through every layer of VGG16, ResNet50, InceptionV3, MobileNetV2 and EfficientNetB0 |
| 📕 | **[Day-7 notes](day-7/README.md)** | What each CNN layer extracts, and the idea behind five famous networks |
| 📓 | **[Day-7 notebook](day-7/cnn_layers_visualized.ipynb)** | Feature maps, favourite patterns and Grad-CAM, with your own photo if you like |
| 📒 | **[Day-6 notes](Day-6/README.md)** | Pooling, LeNet-5 and AlexNet: every layer worked out by hand |
| 📓 | **[Day-6 notebook](Day-6/pooling_lenet_alexnet.ipynb)** | Pooling tested against Keras, LeNet-5 trained and tested (98.12 %), AlexNet step by step |
| 📙 | **[Day-5 notes](Day-5/README.md)** | Padding and strides: theory, formulas, Keras experiment |
| 📓 | **[Day-5 notebook](Day-5/padding_and_strides_demo.ipynb)** | Same vs valid vs stride 2 on MNIST |
| 📘 | **[Day-4 notes](Day-4/README.md)** | Convolution maths: worked example, formulas, sources |
| 📗 | **[Day-3 notes](Day-3/README.md)** | CNN theory with diagrams and worked examples |
| 📓 | **[Day-2 notebooks](Day-2/)** | 8 OpenCV notebooks |

## 📚 What you will learn (70 topics)

Every topic is marked ✅ and linked to the exact place it is taught. Click a topic to start.

<details open>
<summary><b>Day 2 · OpenCV fundamentals: 10 topics</b></summary>

| | Topic | You will learn |
|:---:|---|---|
| ✅ | [**Reading images**](Day-2/reading%20image.ipynb) | cv2.imread, image shape, showing photos inline |
| ✅ | [**Reading videos**](Day-2/reading%20video.ipynb) | cv2.VideoCapture frame by frame, quit with q |
| ✅ | [**Grayscale conversion**](Day-2/basic%20function.ipynb) | cv2.cvtColor from BGR to gray |
| ✅ | [**Gaussian blur**](Day-2/basic%20function.ipynb) | smoothing noise with cv2.GaussianBlur |
| ✅ | [**Canny edge detection**](Day-2/basic%20function.ipynb) | finding edges with cv2.Canny |
| ✅ | [**Cropping**](Day-2/croping%20image.ipynb) | cutting regions with NumPy slicing |
| ✅ | [**Resizing**](Day-2/resize%20image.ipynb) | changing image size with cv2.resize |
| ✅ | [**Drawing shapes and text**](Day-2/shapes%20text.ipynb) | line, rectangle, circle, putText |
| ✅ | [**Warp perspective**](Day-2/wrap_prespective.ipynb) | a top-down view from four points |
| ✅ | [**Joining images**](Day-2/joining%20image.ipynb) | np.hstack and np.vstack |
| ⏳ | **Reading the webcam** | live video from your camera. Coming soon |

</details>

<details open>
<summary><b>Day 3 · CNN theory: 14 topics</b></summary>

| | Topic | You will learn |
|:---:|---|---|
| ✅ | [**Where CNN fits**](Day-3/README.md#1-where-cnn-fits-in-deep-learning) | ANN vs CNN vs RNN, and which data each suits |
| ✅ | [**What is a CNN**](Day-3/README.md#2-what-is-a-cnn) | networks for grid-shaped data like images |
| ✅ | [**ANN vs CNN**](Day-3/README.md#3-ann-vs-cnn-matrix-multiplication-vs-convolution) | matrix multiplication vs convolution |
| ✅ | [**History: LeNet-5**](Day-3/README.md#4-history-lenet-5-1998) | Yann LeCun's 1998 digit recogniser |
| ✅ | [**CNN architecture**](Day-3/README.md#5-cnn-architecture) | conv, pooling, flatten, fully connected, softmax |
| ✅ | [**Filters and edge detection**](Day-3/README.md#6-filters-kernels-and-edge-detection) | kernels, Sobel, hand-made vs learned |
| ✅ | [**Maths of each layer**](Day-3/README.md#7-the-maths-behind-each-layer) | output size, parameters, ReLU, max pooling |
| ✅ | [**Backpropagation in a CNN**](Day-3/README.md#8-backpropagation-in-a-cnn) | how gradients update the kernels |
| ✅ | [**Why not an ANN for images**](Day-3/README.md#9-why-not-use-an-ann-for-images) | cost, overfitting, lost spatial structure |
| ✅ | [**Overfitting**](Day-3/README.md#10-the-overfitting-problem) | the signs, and how to reduce it |
| ✅ | [**Data augmentation**](Day-3/README.md#11-data-augmentation) | flips, rotations, zooms, brightness |
| ✅ | [**Famous architectures**](Day-3/README.md#12-famous-cnn-architectures-and-keras-applications) | AlexNet, VGG, Inception, ResNet, Keras Applications |
| ✅ | [**Transfer learning**](Day-3/README.md#13-transfer-learning) | freeze an ImageNet model, then fine-tune |
| ✅ | [**Image classification project**](Day-3/README.md#14-project-image-classification) | from folders of photos to a trained model |

</details>

<details open>
<summary><b>Day 4 · Convolution maths (interactive): 14 topics</b></summary>

| | Topic | You will learn |
|:---:|---|---|
| ✅ | [**Input and kernel matrices**](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html#setup) | images as numbers, filters as weights |
| ✅ | [**The convolution equation**](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html#setup) | O[i][j] = ΣΣ I[i·S+m][j·S+n] · K[m][n] |
| ✅ | [**Step-by-step calculation**](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html#worked) | all 9 positions, nothing skipped |
| ✅ | [**Sliding-window animation**](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html#animate) | Next, Previous, Play, Pause, Reset |
| ✅ | [**Cross-correlation vs convolution**](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html#concept-a) | why CNNs don't flip the kernel |
| ✅ | [**Element-wise multiplication**](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html#concept-b) | ⊙ vs matrix multiplication |
| ✅ | [**Summation and bias**](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html#concept-c) | nine products into one number, as a dot product |
| ✅ | [**Stride**](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html#concept-d) | S = 1 vs S = 2, and uneven strides |
| ✅ | [**Padding**](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html#concept-e) | valid, same and full padding |
| ✅ | [**Output size formula**](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html#concept-f) | ⌊(N − F + 2P) / S⌋ + 1, with a calculator |
| ✅ | [**Multiple filters**](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html#concept-g) | K filters give K feature maps |
| ✅ | [**Multi-channel input**](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html#concept-g) | RGB filters and parameter counting |
| ✅ | [**Hand-calculation practice**](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html#practice) | 8 exercises with hidden solutions |
| ✅ | [**Revision and self-test**](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html#notes) | formulas, common mistakes, 5 questions |

</details>

<details open>
<summary><b>Day 5 · Padding and strides: 10 topics</b></summary>

| | Topic | You will learn |
|:---:|---|---|
| ✅ | [**Why padding**](Day-5/README.md#1-why-padding) | the image shrinks and border pixels get lost |
| ✅ | [**How padding works**](Day-5/README.md#2-how-padding-works) | zero padding, padded size n + 2p |
| ✅ | [**Valid vs same padding**](Day-5/README.md#3-valid-vs-same-padding) | Keras `padding='valid'` and `'same'` |
| ✅ | [**How much padding**](Day-5/README.md#4-how-much-padding) | p = (f − 1) / 2, why it is 1 for a 3×3 filter |
| ✅ | [**What is stride**](Day-5/README.md#5-what-is-stride) | s = 1 vs s = 2, how far the filter jumps |
| ✅ | [**Why use a stride**](Day-5/README.md#6-why-use-a-stride) | faster, fewer parameters, higher-level features |
| ✅ | [**Output size formula**](Day-5/README.md#7-the-output-size-formula) | ⌊(n + 2p − f) / s⌋ + 1 with a worked example |
| ✅ | [**Padding and strides in Keras**](Day-5/README.md#8-padding-and-strides-in-keras) | `Conv2D(..., padding, strides)` |
| ✅ | [**Same vs valid vs stride 2**](Day-5/README.md#9-the-experiment-same-vs-valid-vs-stride-2) | 3 MNIST models: 3.23 M vs 2.00 M vs 0.82 M params |
| ✅ | [**Revision and common mistakes**](Day-5/README.md#10-revision) | formula sheet and the errors to avoid |

<details open>
<summary><b>Day 6 · Pooling, LeNet-5 and AlexNet: 12 topics</b></summary>

| | Topic | You will learn |
|:---:|---|---|
| ✅ | [**The memory problem**](Day-6/README.md#problem-1-memory) | 228×228×3 with 100 filters: 19.5 MiB per image, 19 GiB for 1,000 |
| ✅ | [**Translation variance**](Day-6/README.md#problem-2-translation-variance) | shift a digit 1 px and measure what changes |
| ✅ | [**What pooling does**](Day-6/README.md#2-what-pooling-does) | downsample, keep the dominant feature, 0 parameters |
| ✅ | [**How pooling works**](Day-6/README.md#3-how-pooling-works) | 2×2 window, stride 2, a worked 4×4 example |
| ✅ | [**Types of pooling**](Day-6/README.md#4-types-of-pooling) | max, average, global max, global average |
| ✅ | [**Pooling in Keras**](Day-6/README.md#5-pooling-in-keras) | the Day-5 model drops from 3.23 M to 57 K params |
| ✅ | [**LeNet-5 architecture**](Day-6/README.md#6-lenet-5-1998) | the 1998 paper, its diagram, why "7 layers" and "5" |
| ✅ | [**LeNet-5 step by step**](Day-6/README.md#step-by-step) | 32 → 28 → 14 → 10 → 5, 61,706 params (60,840 in the paper) |
| ✅ | [**AlexNet architecture**](Day-6/README.md#7-alexnet-2012) | ReLU, dropout, overlapping pooling, LRN, 2 GPUs |
| ✅ | [**AlexNet maths**](Day-6/README.md#step-by-step-single-stream-version) | every layer’s size and params, 62.4 M total, 227 not 224 |
| ✅ | [**Params vs compute vs memory**](Day-6/README.md#where-the-parameters-the-work-and-the-memory-are) | 94 % of params in FC layers, 95 % of work in conv layers |
| ✅ | [**Tested notebook**](Day-6/pooling_lenet_alexnet.ipynb) | hand maths = Keras, LeNet-5 scores 98.12 % on the test set |

</details>

<details open>
<summary><b>Day 7 · What each CNN layer sees: 10 topics</b></summary>

| | Topic | You will learn |
|:---:|---|---|
| ✅ | [**What each part of VGG16 extracts**](day-7/README.md#1-the-short-answer) | colours → lines → textures → shapes → object parts |
| ✅ | [**Two ways to look inside**](day-7/README.md#2-two-ways-to-look-inside) | feature maps show where, favourite patterns show what |
| ✅ | [**VGG16, all 16 layers**](day-7/README.md#3-vgg16-all-16-layers) | size, parameters, receptive field and job of every layer |
| ✅ | [**What each layer notices**](day-7/README.md#testing-early--local-deep--whole-object) | shuffle a photo: first layer changes 4 %, last 73 % |
| ✅ | [**ResNet50**](day-7/README.md#resnet50-2015-add-the-input-back) | F(x) + x: learn only the change |
| ✅ | [**InceptionV3**](day-7/README.md#inceptionv3-2015-several-filter-sizes-at-once) | four paths side by side, then stacked |
| ✅ | [**MobileNetV2**](day-7/README.md#mobilenetv2-2018-split-the-convolution) | depthwise + 1×1: 8.5× fewer weights |
| ✅ | [**EfficientNetB0**](day-7/README.md#efficientnetb0-2019-channel-attention-and-balanced-scaling) | turns useful channels up and others off |
| ✅ | [**Grad-CAM**](day-7/README.md#5-same-photo-five-networks) | where five networks look in the same photo |
| ✅ | [**Tested notebook**](day-7/cnn_layers_visualized.ipynb) | every claim checked against the real networks |

</details>

## 🗺️ Learning journey

| Day | Topic | Status | Open |
|:---:|---|:---:|---|
| **07** | What each CNN layer sees: VGG16, ResNet, Inception, MobileNet, EfficientNet | ✅ New | [▶️ Live lab](https://shamiulriyad.github.io/Computer-Vision-Learning/day-7/cnn_vision_lab.html) · [Notes](day-7/README.md) · [Notebook](day-7/cnn_layers_visualized.ipynb) · [Checker](day-7/verify_day7.py) · [Quick notes](day-7/learning.txt) |
| **06** | Pooling, LeNet-5 and AlexNet | ✅ Done | [Notes](Day-6/README.md) · [Notebook](Day-6/pooling_lenet_alexnet.ipynb) · [Checker](Day-6/verify_day6.py) · [Quick notes](Day-6/learning.txt) |
| **05** | Padding and strides in a CNN | ✅ Done | [▶️ Live lab](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-5/padding_stride_lab.html) · [Notes](Day-5/README.md) · [Notebook](Day-5/padding_and_strides_demo.ipynb) · [Quick notes](Day-5/learning.txt) |
| **04** | The convolution operation (maths first) | ✅ Done | [▶️ Live lab](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html) · [Notes](Day-4/README.md) · [Code](Day-4/) |
| **03** | Convolutional Neural Networks (theory) | ✅ Done | [Notes](Day-3/README.md) · [Notebook](Day-3/filters_demo.ipynb) |
| **02** | OpenCV fundamentals | ✅ Done | [Notebooks](Day-2/) |

---

## Day 7: What does each CNN layer see?

> **[▶️ Open the CNN Vision Lab](https://shamiulriyad.github.io/Computer-Vision-Learning/day-7/cnn_vision_lab.html)**. It runs in the browser; nothing to install.

📗 **[Read the full notes](day-7/README.md)** · 📓 **[cnn_layers_visualized.ipynb](day-7/cnn_layers_visualized.ipynb)** · ✅ **[verify_day7.py](day-7/verify_day7.py)** · 📝 **[Quick notes](day-7/learning.txt)**

Open five pretrained networks and look at what every layer extracts from one photo.

- **VGG16, all 16 layers**: from colours and edges, through textures and shapes, to object parts
- **Two views of every conv layer**: the pattern a filter likes best, and where it fires in the photo
- **Four other ideas**: ResNet50 (add the input back), InceptionV3 (filter sizes in parallel), MobileNetV2 (depthwise convolution), EfficientNetB0 (channel attention)
- **Tested**: sizes and parameters of all 16 layers match the real network; `verify_day7.py` re-checks 49 numbers

![Grad-CAM of five networks on the same photo](day-7/images/gradcam_five_networks.png)

## Day 6: Pooling, LeNet-5 and AlexNet

📗 **[Read the full notes](Day-6/README.md)** · 📓 **[pooling_lenet_alexnet.ipynb](Day-6/pooling_lenet_alexnet.ipynb)** · ✅ **[verify_day6.py](Day-6/verify_day6.py)** · 📝 **[Quick notes](Day-6/learning.txt)**

Why a CNN puts a pooling layer after its convolutions, and how pooling shapes the two classic architectures.

- **Two problems with convolution alone**: memory (one 228×228×3 photo through 100 filters = 19.5 MiB; 1,000 photos = 19 GiB) and translation variance (a 1-pixel shift changes the features)
- **Pooling**: max, average, global max, global average; 2×2 with stride 2 halves the size, keeps the dominant feature and has 0 parameters
- **LeNet-5 (1998)**: the paper, its diagram redrawn, every layer's size and parameters (61,706; 60,840 in the paper)
- **AlexNet (2012)**: every layer's size, parameters and multiply-adds; why 227 and not 224; why the paper says 60 M
- **Tested**: our NumPy pooling equals Keras; every hand-calculated shape equals the Keras model; LeNet-5 reaches **98.12 %** on 10,000 unseen test digits; `verify_day6.py` re-checks all 63 numbers in the notes

| | LeNet-5 | AlexNet |
|---|---:|---:|
| Input | 32×32×1 | 227×227×3 |
| Parameters | 61,706 | 62,378,344 |
| Multiply-adds per image | 416,520 | 1,135,256,096 |

![LeNet-5 architecture](Day-6/images/lenet5_architecture.png)

## Day 5: Padding and strides

> **[▶️ Open the Padding & Stride Lab](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-5/padding_stride_lab.html)**. It runs in the browser; nothing to install.

📗 **[Read the full notes](Day-5/README.md)** · 📓 **[padding_and_strides_demo.ipynb](Day-5/padding_and_strides_demo.ipynb)** · 📝 **[Quick notes](Day-5/learning.txt)**

How padding and stride decide the size of every feature map, and what that does to the size of the model.

- **Padding**: why (shrinking images, lost borders), zero padding, `valid` vs `same`, `p = (f − 1) / 2`
- **Stride**: what it is, and why `s > 1` means faster training and higher-level features
- **Formula**: `⌊(n + 2p − f) / s⌋ + 1`, with a worked example (28 → 14)
- **Interactive lab**: animated filter over padded input (any n, f, p, s), stride side by side, calculator, live network planner, 9 practice questions + endless random ones
- **Experiment**: the same Keras CNN on MNIST three times:

| Model | Conv output | Total params |
|---|---|---:|
| `same`, stride 1 | 28 → 28 → 28 | 3,231,498 |
| `valid`, stride 1 | 26 → 24 → 22 | 2,002,698 |
| `same`, stride 2 | 14 → 14 → 14 | 823,050 |

Conv layers always have 320 + 9,248 + 9,248 parameters; the difference is all in the Dense layer after `Flatten`. One stride of 2 cuts the model to about a quarter.

## Day 4: The convolution operation

> **[▶️ Open the Convolution Lab](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html)**. It runs in the browser; nothing to install.

How a CNN filter turns an input matrix into a feature map, with every multiplication written out.

- **Full calculation**: a 5×5 input and a 3×3 kernel, all 9 positions: region ⊙ kernel → sum → output cell
- **Animated filter**: Next, Previous, Play, Pause and Reset, with switchable kernel, stride and padding
- **Concepts A–G**: cross-correlation vs convolution, stride, padding, `⌊(N − F + 2P) / S⌋ + 1`, multiple filters
- **Practice**: 8 hand-calculation exercises with hidden step-by-step solutions
- **Verified**: [`verify_convolution.py`](Day-4/verify_convolution.py) checks every answer with NumPy

## Day 3: Convolutional Neural Networks

📗 **[Read the full notes](Day-3/README.md)** · 📓 **[filters_demo.ipynb](Day-3/filters_demo.ipynb)**

<details>
<summary><b>What's covered</b></summary>

- **Where CNN fits**: ANN for tabular data, CNN for grids like images, RNN for sequences
- **History**: LeNet-5 (Yann LeCun, 1998) for handwritten digit recognition
- **Architecture**: Convolution + ReLU → Pooling → Flatten → Fully connected → Softmax
- **Filters**: kernels, Sobel edge detection, hand-made vs learned filters, shown on real photos
- **Maths**: convolution, output size, parameter count, ReLU, max pooling, softmax
- **Backpropagation**: how gradients flow back through each layer to update the kernels
- **Why not an ANN for images**: computation cost, overfitting, lost spatial structure
- **Data augmentation**: flips, rotations, zooms and brightness changes against overfitting
- **Famous models**: LeNet-5, AlexNet, VGG, Inception, ResNet-50 with Keras Applications
- **Transfer learning**: freeze an ImageNet model, train a new head, then fine-tune

The notebook compares RGB and BGR, splits colour channels, and runs a Sobel filter written from scratch, checked against `cv2.filter2D`. Figures are generated by [`make_figures.py`](Day-3/make_figures.py).

</details>

## Day 2: OpenCV fundamentals

| Topic | Notebook | What it shows |
|---|---|---|
| Reading images | [📓 reading image](Day-2/reading%20image.ipynb) | `cv2.imread`, image shape, fitting large photos on screen |
| Reading videos | [📓 reading video](Day-2/reading%20video.ipynb) | `cv2.VideoCapture` frame by frame, press `q` to quit |
| Basic functions | [📓 basic function](Day-2/basic%20function.ipynb) | Grayscale, `GaussianBlur`, `Canny` edges |
| Cropping | [📓 croping image](Day-2/croping%20image.ipynb) | NumPy slicing `image[y1:y2, x1:x2]` |
| Resizing | [📓 resize image](Day-2/resize%20image.ipynb) | `cv2.resize` |
| Shapes and text | [📓 shapes text](Day-2/shapes%20text.ipynb) | `line`, `rectangle`, `circle`, `putText` |
| Warp perspective | [📓 wrap_prespective](Day-2/wrap_prespective.ipynb) | `getPerspectiveTransform` + `warpPerspective` |
| Joining images | [📓 joining image](Day-2/joining%20image.ipynb) | `np.hstack` / `np.vstack` |
| Reading webcam | ⏳ To do | |

---

## 🚀 Getting started

```bash
git clone https://github.com/shamiulriyad/Computer-Vision-Learning.git
cd Computer-Vision-Learning
pip install -r requirements.txt     # opencv-python, matplotlib
pip install tensorflow "numpy<2.5"   # only for the Day-5, Day-6 and Day-7 notebooks
```

Open the notebooks with Jupyter or VS Code (Jupyter extension), **from inside their day folder** (for example `Day-2/`) so the `data/...` image paths resolve. The Convolution Lab needs nothing: open the [live link](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html), or open `Day-4/convolution_lab.html` locally.

## 📁 Project structure

```
Computer-Vision-Learning/
├── index.html          website homepage (GitHub Pages)
├── Day-2/              OpenCV notebooks + data/ sample images
├── Day-3/              CNN notes, figures, filters notebook
├── Day-4/              Convolution Lab (HTML/JS), notes, NumPy verifier
├── Day-5/              Padding & Stride Lab (single HTML file), notes, Keras notebook
├── Day-6/              Pooling, LeNet-5, AlexNet: notes, diagrams, tested notebook, number checker
└── day-7/              CNN Vision Lab (HTML), notes, tested notebook, figure script, number checker
```

<details>
<summary><b>💡 Tips and known issues</b></summary>

- **Video files aren't in the repo.** `.mp4` files are git-ignored (GitHub's 100 MB limit). Put your own video at `Day-2/data/video.mp4`.
- **`cv2.imshow` in VS Code** opens a pop-up window that can hide behind the editor. Press a key in it to continue, or display images inline with matplotlib.
- **Colour order.** OpenCV uses BGR, matplotlib expects RGB: `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`.
- **Joining images.** `np.hstack` needs equal heights, `np.vstack` equal widths, and both need the same number of channels.

</details>

## 📄 License

[MIT](LICENSE) © shamiulriyad
