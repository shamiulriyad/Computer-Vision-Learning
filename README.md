<div align="center">

# Computer Vision Learning

**Learning computer vision one day at a time: from reading an image to seeing what every layer of a CNN sees.**

<a href="https://shamiulriyad.github.io/Computer-Vision-Learning/"><img src="https://img.shields.io/badge/Visit_the_website-4357e6?style=for-the-badge&logo=githubpages&logoColor=white" alt="Visit the website"></a>

<img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV">
<img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy">
<img src="https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white" alt="Keras">
<img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter">
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e?style=flat-square" alt="MIT licence"></a>

</div>

![One photo, five networks: where each one looks before it answers "sports car"](day-7/images/gradcam_five_networks.png)

## ▶️ Try it in your browser

Five interactive labs. Nothing to install.

<table>
  <tr>
    <td width="33%" valign="top">
      <a href="https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html"><img src="assets/lab_day4.png" alt="Convolution Lab: a 3×3 filter sliding over a 5×5 input"></a>
      <br><b><a href="https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html">Convolution Lab</a></b>
      <br>Watch a filter slide, with every multiplication written out.
    </td>
    <td width="33%" valign="top">
      <a href="https://shamiulriyad.github.io/Computer-Vision-Learning/Day-5/padding_stride_lab.html"><img src="assets/lab_day5.png" alt="Padding and Stride Lab: a filter moving over a padded input"></a>
      <br><b><a href="https://shamiulriyad.github.io/Computer-Vision-Learning/Day-5/padding_stride_lab.html">Padding &amp; Stride Lab</a></b>
      <br>Change the padding and stride, and see the output size change.
    </td>
    <td width="33%" valign="top">
      <a href="https://shamiulriyad.github.io/Computer-Vision-Learning/day-7/cnn_vision_lab.html"><img src="assets/lab_day7.png" alt="CNN Vision Lab: filter patterns and feature maps of VGG16"></a>
      <br><b><a href="https://shamiulriyad.github.io/Computer-Vision-Learning/day-7/cnn_vision_lab.html">CNN Vision Lab</a></b>
      <br>Click through every layer of VGG16, ResNet50 and three more.
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top">
      <a href="https://shamiulriyad.github.io/Computer-Vision-Learning/day-8/augmentation_lab.html"><img src="assets/lab_day8.png" alt="Augmentation Lab: a car photo before and after a rotation"></a>
      <br><b><a href="https://shamiulriyad.github.io/Computer-Vision-Learning/day-8/augmentation_lab.html">Augmentation Lab</a></b>
      <br>Flip, turn and stretch a photo, and follow one pixel through the maths.
    </td>
    <td width="33%" valign="top">
      <a href="https://shamiulriyad.github.io/Computer-Vision-Learning/Day-9/backprop_lab.html"><img src="assets/lab_day9.png" alt="Backprop Lab: every number of a tiny CNN with its gradient below"></a>
      <br><b><a href="https://shamiulriyad.github.io/Computer-Vision-Learning/Day-9/backprop_lab.html">Backprop Lab</a></b>
      <br>Step through the forward and backward pass, then train the network.
    </td>
  </tr>
</table>

## 🗺️ The journey

| Day | Topic | What you learn | Open |
|:---:|---|---|---|
| **9** | **Backpropagation in a CNN** | The maths words, forward and backward pass by hand, how a filter learns | [Notes](Day-9/README.md) · [Notebook](Day-9/backpropagation_cnn.ipynb) · [Lab](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-9/backprop_lab.html) |
| **8** | **Data augmentation** | Flips, rotation, zoom, crop, shift, stretch: how each works and which ones help | [Notes](day-8/README.md) · [Notebook](day-8/data_augmentation.ipynb) · [Lab](https://shamiulriyad.github.io/Computer-Vision-Learning/day-8/augmentation_lab.html) |
| **7** | **What each CNN layer sees** | VGG16 layer by layer, ResNet, Inception, MobileNet, EfficientNet, Grad-CAM | [Notes](day-7/README.md) · [Notebook](day-7/cnn_layers_visualized.ipynb) · [Lab](https://shamiulriyad.github.io/Computer-Vision-Learning/day-7/cnn_vision_lab.html) |
| **6** | **Pooling, LeNet-5, AlexNet** | Max and average pooling, two classic networks worked out by hand | [Notes](Day-6/README.md) · [Notebook](Day-6/pooling_lenet_alexnet.ipynb) |
| **5** | **Padding and strides** | Same vs valid padding, stride, the output size formula | [Notes](Day-5/README.md) · [Notebook](Day-5/padding_and_strides_demo.ipynb) · [Lab](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-5/padding_stride_lab.html) |
| **4** | **The convolution operation** | The maths of a filter, step by step, with 8 exercises | [Notes](Day-4/README.md) · [Lab](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-4/convolution_lab.html) |
| **3** | **CNN theory** | Architecture, edge filters, backpropagation, transfer learning | [Notes](Day-3/README.md) · [Notebook](Day-3/filters_demo.ipynb) |
| **2** | **OpenCV basics** | Read, crop, resize, draw, blur, find edges, warp | [Notebooks](Day-2/) |

Looking for one topic? The website has [all 100 topics, each linked to where it is taught](https://shamiulriyad.github.io/Computer-Vision-Learning/#topics).

## 🚀 Run it yourself

```bash
git clone https://github.com/shamiulriyad/Computer-Vision-Learning.git
cd Computer-Vision-Learning
pip install -r requirements.txt        # Day 2 and 3
pip install tensorflow "numpy<2.5"     # Day 5 to 9 notebooks
```

Open each notebook **from inside its own day folder**, so the image paths work.

<details>
<summary><b>Day 2: all 8 OpenCV notebooks</b></summary>

| Notebook | What it shows |
|---|---|
| [Reading images](Day-2/reading%20image.ipynb) | `cv2.imread`, image shape |
| [Reading videos](Day-2/reading%20video.ipynb) | `cv2.VideoCapture`, frame by frame |
| [Basic functions](Day-2/basic%20function.ipynb) | grayscale, Gaussian blur, Canny edges |
| [Cropping](Day-2/croping%20image.ipynb) | NumPy slicing `image[y1:y2, x1:x2]` |
| [Resizing](Day-2/resize%20image.ipynb) | `cv2.resize` |
| [Shapes and text](Day-2/shapes%20text.ipynb) | `line`, `rectangle`, `circle`, `putText` |
| [Warp perspective](Day-2/wrap_prespective.ipynb) | a top-down view from four points |
| [Joining images](Day-2/joining%20image.ipynb) | `np.hstack`, `np.vstack` |

</details>

<details>
<summary><b>Tips and known issues</b></summary>

- **Video files are not in the repo** (GitHub's limit is 100 MB per file). Put your own at `Day-2/data/video.mp4`.
- **`cv2.imshow` in VS Code** opens a window that can hide behind the editor. Press a key in it to continue.
- **Colours look wrong?** OpenCV uses BGR, matplotlib expects RGB: `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`.
- **Joining images:** `np.hstack` needs equal heights, `np.vstack` equal widths, and both need the same number of channels.
- **TensorFlow does not start?** Version 2.22 fails with NumPy 2.6. Install `"numpy<2.5"`.

</details>

## 📄 License

[MIT](LICENSE) © shamiulriyad
