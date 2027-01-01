# Day-9: How backpropagation works in a CNN

Day 4 to 6 showed how a CNN turns an image into an answer. But who chose the numbers inside the filters? Nobody. The network finds them itself, with **backpropagation**. This page explains it from zero: first the maths words, then an ANN, then a CNN so small that you can calculate **every number by hand**.

> ▶️ **Interactive page:** [Backprop Lab](https://shamiulriyad.github.io/Computer-Vision-Learning/Day-9/backprop_lab.html) (step through both passes, then train it) · 📓 **Notebook:** [backpropagation_cnn.ipynb](backpropagation_cnn.ipynb) · ✅ **Number checker:** [verify_day9.py](verify_day9.py) · 📝 **Quick notes:** [learning.txt](learning.txt) · ⬅️ **Previous day:** [Day-8 Data augmentation](../day-8/README.md)

![A random filter turns into an edge filter after 3,000 training steps](images/learn_filter.png)

*Nobody typed in the filter on the right. It started random, and backpropagation found it. ([Section 10](#10-what-it-can-do))*

---

## 1. The short answer

Training repeats four steps:

| Step | What happens | Direction |
|---|---|---|
| **1. Forward pass** | the image goes through all layers and becomes a prediction | image → answer |
| **2. Loss** | one number that says how wrong the prediction is | |
| **3. Backward pass** | for every weight: does the loss go up or down if this weight grows? | answer → image |
| **4. Update** | move every weight a little in the direction that lowers the loss | |

**Backpropagation is step 3.** It is a fast way to find the slope for *all* weights in one go. Step 4 has its own name, **gradient descent**.

> Think of a football team that lost. The coach goes back from the goal: who let the shot through, who lost the ball before that? Everyone gets a share of the blame, and everyone trains on exactly that.

---

## 2. The maths words

You need only a few. Read this once, and come back when a symbol looks strange.

| Word | Symbol | In plain words |
|---|:-:|---|
| **Weight, bias** | `w`, `b` | the numbers the network learns |
| **Loss** | `L` | how wrong the answer is. 0 is perfect |
| **Derivative** | `dL/dw` | the slope: if `w` grows a little, how much does `L` change? |
| **Partial derivative** | `∂L/∂w` | the same, when there are many weights and only **this one** moves. Say "del L, del w" |
| **Gradient** | `∇L` | all partial derivatives together, one for each weight |
| **Chain rule** | `∂L/∂w = ∂L/∂u · ∂u/∂w` | for steps behind each other, **multiply** the slopes |
| **Learning rate** | `lr` or `η` | how big a step we take, for example 0.1 |
| **Sum** | `Σ` | add everything up |
| **Element-wise product** | `⊙` | multiply number by number, in the same place |
| **Sigmoid** | `σ(z) = 1 / (1 + e⁻ᶻ)` | squeezes any number into 0..1, so we can read it as a probability |
| **ReLU** | `max(0, z)` | negative becomes 0, positive stays |
| **Epoch, batch** | | one round through all training images; the small group used for one update |

### Derivative = slope

Take a network with one weight: input 3, and the right answer is 9. The prediction is `3w` and the loss is `L = (3w − 9)²`. The best weight is clearly 3. We start at `w = 2`:

![The loss curve with its slope at w = 2, and three learning rates](images/slope.png)

- At `w = 2` the loss is (6 − 9)² = **9** and the slope is **−18**.
- **Minus** means: if `w` grows, the loss **falls**. So `w` should grow.
- **18** means: the loss changes about 18 times as fast as `w`.

Check it: `w = 2.01` gives a loss of 8.8209. The change is −0.1791, which is almost −18 × 0.01.

### Chain rule = multiply the slopes

The loss is made in two steps: `u = 3w`, then `L = (u − 9)²`.

```
w ──► u = 3w ──► L = (u − 9)²

∂u/∂w = 3                        1 more w gives 3 more u
∂L/∂u = 2(u − 9) = 2(6 − 9) = −6
∂L/∂w = ∂L/∂u · ∂u/∂w = −6 · 3 = −18
```

A network is the same thing with more steps. **Backpropagation is the chain rule, worked out from the loss back to the image.** Going backwards is fast because every layer can reuse the result of the layer behind it.

### Gradient descent = walk downhill

```
new weight = old weight − learning rate · gradient
```

The **minus** is there because the gradient points uphill and we want to go down. With a learning rate of 0.05: `2 − 0.05 · (−18) = 2.9`, and the loss drops from 9 to 0.09. The picture shows why the learning rate matters: 0.01 is slow, and 0.12 jumps over the valley, further every time.

---

## 3. First an ANN

An **ANN** (artificial neural network) is made of dense layers: every input is connected to every neuron. Each neuron does two things:

```
z = w1·x1 + w2·x2 + ... + b        multiply and add
a = f(z)                           activation, for example ReLU
```

```mermaid
flowchart LR
    x1((x1 = 1)) --> h1((h1))
    x1 --> h2((h2))
    x2((x2 = 2)) --> h1
    x2 --> h2
    h1 --> o((z)) --> p[sigmoid] --> L[loss]
    h2 --> o
```

**Forward**, with weights h1: (1, 0.5), h2: (−1, 0.25), output: (0.5, 1), output bias −0.5, and right answer y = 1:

```
h1:  1·1 + 0.5·2   =  2      ReLU →  2
h2: −1·1 + 0.25·2  = −0.5    ReLU →  0
z    = 0.5·2 + 1·0 − 0.5 = 0.5
p    = σ(0.5) = 0.622
L    = −ln(0.622) = 0.474
```

**Backward**, from the loss to the input:

```
∂L/∂z            = p − y                = 0.622 − 1 = −0.378
output weights   = ∂L/∂z · (h1, h2)     = −0.378 · (2, 0)   = (−0.755, 0)
back to h1, h2   = ∂L/∂z · (0.5, 1)     = (−0.189, −0.378)
through ReLU     = h1 open, h2 closed   = (−0.189, 0)
weights of h1    = −0.189 · (x1, x2)    = (−0.189, −0.378)
weights of h2    = 0 · (x1, x2)         = (0, 0)
```

So a dense layer has one simple rule: **gradient of a weight = error at its output × number at its input.** A CNN uses the same rule.

---

## 4. ANN and CNN: what is different?

```mermaid
flowchart LR
    I[Image] --> C["Conv<br/>learns filters"] --> R[ReLU] --> P[Max pool] --> F[Flatten] --> D["Dense<br/>learns weights"] --> S[Sigmoid or softmax] --> L[Loss]
    L -.-> S -.-> D -.-> F -.-> P -.-> R -.-> C
```

*Solid arrows: forward. Dotted arrows: backward.*

| | ANN | CNN |
|---|---|---|
| Layers | dense | conv and pooling, then dense |
| One weight is used | once per image | at **every position** of the filter |
| Gradient of one weight | one product | the **sum** over all those positions |
| Layers without weights | activation | activation, pooling, flatten: they only pass the gradient on |
| Chain rule, loss, update | the same | the same |

The one new idea is the **sum**. A filter weight helps to make every pixel of the feature map, so it gets a share of the error from every pixel.

---

## 5. Our tiny CNN

A 5×5 image, one 2×2 filter, and one question with the answer yes (`y = 1`) or no (`y = 0`). Here the right answer is **yes**.

| Layer | Output | Numbers to learn |
|---|---|--:|
| Image `X` | 5×5 | 0 |
| Convolution with filter `K`, bias `b` | 4×4 `Z` | 5 |
| ReLU | 4×4 `A` | 0 |
| Max pool 2×2, stride 2 | 2×2 `P` | 0 |
| Flatten | 4 | 0 |
| Dense with weights `w`, bias `c` | 1 number `z` | 5 |
| Sigmoid | probability `p` | 0 |
| | | **10** |

![Every number of the forward pass and the backward pass](images/tiny_cnn.png)

*Blue = positive, red = negative. Gradients are rounded to 2 decimals.*

## 6. Forward pass, step by step

**Step 1. Convolution.** Put the filter on the image, multiply, add, add the bias. Top-left corner:

```
window [1 0]   filter [ 0.5   1  ]     1·0.5 + 0·1 + 2·(−1) + 2·(−0.5) − 0.5 = −3
       [2 2]          [−1   −0.5 ]
```

Do this at all 4×4 positions and you get `Z`.

**Step 2. ReLU.** Negative numbers become 0: −3 → 0, and 1.5 stays 1.5.

**Step 3. Max pool.** Keep the largest number in each 2×2 window: **2, 1.5, 0, 2.5**. In the lower left window everything was 0.

**Step 4. Flatten and dense.**

```
z = 2·(−1) + 1.5·(−0.5) + 0·(−1) + 2.5·0.5 + 0.5 = −1
```

**Step 5. Sigmoid.** `p = 1 / (1 + e¹) = 0.269`. The network says "yes" with only 26.9 %.

**Step 6. Loss.** For a yes/no question we use **binary cross-entropy**:

```
L = −[ y·ln(p) + (1 − y)·ln(1 − p) ]  =  −ln(0.269)  =  1.313      (because y = 1)
```

## 7. Backward pass, step by step

Now we go back and ask at every step: *how does the loss change if this number grows a little?*

**Step 1. Loss and sigmoid.** Two slopes, multiplied:

```
∂L/∂p = −1/p        = −3.718
∂p/∂z = p · (1 − p) =  0.197
∂L/∂z = −3.718 · 0.197 = −0.731
```

There is a shortcut, and it is always the same: **`∂L/∂z = p − y`** = 0.269 − 1 = −0.731. It is simply *prediction minus right answer*. (With softmax and many classes it is `p − y` for each class.)

**Step 2. Dense weights.** Error × input, exactly as in the ANN:

```
∂L/∂w = −0.731 · (2, 1.5, 0, 2.5) = (−1.462, −1.097, 0, −1.828)
∂L/∂c = −0.731
```

The third weight gets 0. Its input was 0, so it had no influence on this answer.

**Step 3. Back to the pooling output.** Error × weight, then put the 4 numbers back into the 2×2 shape (the opposite of flatten):

```
∂L/∂P = −0.731 · (−1, −0.5, −1, 0.5) = [0.731   0.366]
                                       [0.731  −0.366]
```

**Step 4. Back through max pool.** Only the **winner** of each window changed the output, so only the winner gets the gradient. All others get 0. This is why the network must remember *where* each maximum was.

**Step 5. Back through ReLU.** ReLU is a gate. Was `Z` positive? The gradient passes unchanged. Was it negative? The gate is closed and the gradient is 0. The lower left window had only negative numbers, so its 0.731 stops here. Three numbers are left:

```
∂L/∂Z:   0.366 at row 0, column 2
         0.731 at row 1, column 0
        −0.366 at row 2, column 3
```

**Step 6. The filter.** This is the heart of it. Each filter weight collects *error × the pixel it was lying on*, over all positions. For the top-left weight those pixels are X[0,2], X[1,0] and X[2,3], and all three are 2:

```
∂L/∂K[0,0] = 0.366·2 + 0.731·2 + (−0.366)·2 = 1.462
```

All four weights, and the bias, which collects the errors themselves:

```
∂L/∂K = [1.462  1.462]        ∂L/∂b = 0.366 + 0.731 − 0.366 = 0.731
        [0.366  0.731]
```

This is a convolution again: slide `∂L/∂Z` over the image `X`, multiply and add.

## 8. The update

`new = old − 0.1 · gradient`, for all 10 numbers at once:

| | Before | Gradient | After |
|---|---|---|---|
| Filter `K` | 0.5, 1, −1, −0.5 | 1.462, 1.462, 0.366, 0.731 | 0.354, 0.854, −1.037, −0.573 |
| Bias `b` | −0.5 | 0.731 | −0.573 |
| Weights `w` | −1, −0.5, −1, 0.5 | −1.462, −1.097, 0, −1.828 | −0.854, −0.390, −1, 0.683 |
| Bias `c` | 0.5 | −0.731 | 0.573 |

Run the forward pass again:

| | Start | After 1 step | After 2 steps | After 10 steps |
|---|--:|--:|--:|--:|
| Probability of "yes" | 0.269 | **0.607** | 0.692 | 0.842 |
| Loss | 1.313 | **0.500** | 0.369 | 0.172 |

One step, and the answer changed from "no" to "yes". Training a real CNN is this, with more numbers and more images.

---

## 9. The rules for every layer

`δ` (delta) is the gradient that arrives from the layer behind.

| Layer | Forward | What it passes back | Gradient for its own weights |
|---|---|---|---|
| **Dense** | `z = W·a + b` | `Wᵀ · δ` | `δ · aᵀ`, and `δ` for the bias |
| **Convolution** | slide `K` over `X` | slide `K`, turned by 180°, over `δ` with full padding | slide `δ` over `X`; the bias gets the sum of `δ` |
| **ReLU** | `max(0, z)` | `δ` where `z > 0`, else 0 | none |
| **Max pool** | largest in the window | `δ` to the winner, 0 to the rest | none |
| **Average pool** | mean of the window | `δ / 4` to each of the 4 pixels (2×2 window) | none |
| **Flatten** | 2D → 1D | the same numbers in the old shape | none |
| **Sigmoid** | `p = σ(z)` | `δ · p(1 − p)` | none |
| **Softmax + cross-entropy** | probabilities | `p − y` for each class | none |

The turned filter is only needed when there is **another conv layer before** this one. You can also see it without turning anything: every output pixel sends `δ · K` back to the window it came from, and overlapping windows are added up.

**More filters, more channels, more images:** each filter does the same with its own feature map. Each channel of a filter uses the channel of `X` it was lying on. For a batch, take the mean over the images.

### How do we know the gradients are right?

**Nudge and look.** Make the first filter weight 0.01 larger and run the forward pass again: the loss goes from 1.3133 to 1.3279. The slope is 0.0147 / 0.01 = 1.47, and backpropagation said 1.462. With a nudge of 0.00001 you get 1.4621. This is called a **gradient check**.

**Then why not always nudge?** Because it needs two forward passes for **every** weight. The small digit CNN below has 13,610 weights, so one update would cost 27,220 forward passes. Backpropagation needs **one** forward and **one** backward pass.

---

## 10. What it can do

All three experiments use backpropagation written by hand with NumPy, without TensorFlow: [backprop_experiment.py](backprop_experiment.py).

**It finds the Sobel filter.** We show one random 3×3 filter a photo and the edge picture we want, and never tell it the filter. After 10 steps the filter already reacts to edges. After 3,000 steps it is `−1 0 1 / −2 0 2 / −1 0 1`: the Sobel filter from Day 3, correct to two decimals.

**It reads digits.** A CNN with 8 filters, max pool and one dense layer sees 5,000 MNIST digits five times. Tested on 10,000 new digits, mean of 5 runs:

| Before training | 1 epoch | 2 | 3 | 4 | 5 |
|--:|--:|--:|--:|--:|--:|
| 7.8 % | 87.2 % | 89.8 % | 91.2 % | 92.2 % | **92.6 %** |

The five runs ended between 92.2 % and 93.1 %. The learning rate falls from 0.1 to 0 during training. With a fixed 0.1 the score jumped up and down from epoch to epoch.

![Digits learned by hand-written backprop, and the size of the gradient in each layer](images/training.png)

## 11. What can go wrong

| Problem | Why | What helps |
|---|---|---|
| **Vanishing gradient** | the slope of sigmoid is never more than 0.25. Ten layers multiply ten small numbers | ReLU, good starting weights, batch normalisation, shortcuts as in ResNet |
| **Exploding gradient** | the same with numbers above 1: the gradient grows in every layer | gradient clipping, smaller learning rate, good starting weights |
| **Dead ReLU** | `z` is negative for every image, so the gate never opens and the weight never changes | smaller learning rate, Leaky ReLU |
| **Learning rate** | too big: the loss jumps or grows. Too small: nothing seems to happen | try 0.1, 0.01, 0.001. Let it fall during training |
| **All weights start equal** | all filters get the same gradient and stay copies of each other | start with random numbers |

The right half of the picture above shows the first problem. In a network with 8 hidden layers and sigmoid, the gradient in layer 1 is about **76,000 times smaller** than in layer 8, so the first layers hardly learn. With ReLU the two are about the same size.

---

## 12. In Keras you never write this

```python
with tf.GradientTape() as tape:                 # records the forward pass
    prediction = model(images, training=True)
    loss = loss_function(labels, prediction)

gradients = tape.gradient(loss, model.trainable_variables)             # the backward pass
optimizer.apply_gradients(zip(gradients, model.trainable_variables))   # the update
```

`model.fit()` does this for every batch. It is called **automatic differentiation**. In the [notebook](backpropagation_cnn.ipynb) we compare it with our hand-made gradients: they are the same.

## 13. Revision

| Question | Answer |
|---|---|
| What does backpropagation calculate? | `∂L/∂w` for every weight |
| Which rule does it use? | the chain rule: multiply the slopes |
| Who changes the weights? | gradient descent: `w − lr · ∂L/∂w` |
| Negative gradient? | the weight will **grow** |
| Sigmoid + cross-entropy | `∂L/∂z = p − y` |
| Dense weight | error × input |
| Filter weight | sum over all positions of error × pixel |
| Max pool | only the winner gets the gradient |
| ReLU | passes where `z > 0`, else 0 |
| Shape of a gradient | always the shape of the thing it belongs to |

**Common mistakes**

- Thinking backpropagation changes the weights. It only finds the slopes, the optimizer makes the change.
- Forgetting the minus in the update. Then the loss goes up.
- Forgetting the sum over all filter positions.
- Giving the max pool gradient to all four pixels.
- Updating `w` first and then using the new `w` for the gradients of earlier layers. Calculate all gradients first, then update.

## Files and how to run them

```bash
pip install numpy matplotlib pillow
cd Day-9
python tiny_cnn.py               # the 10-number CNN: one forward pass, one backward pass, one update
python verify_day9.py            # checks every number on this page
python backprop_experiment.py    # the three experiments, under a minute
python make_figures.py           # draws the figures
```

The notebook also needs `tensorflow`, for the comparison at the end.

## Sources

- D. Rumelhart, G. Hinton, R. Williams, [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0), Nature, 1986
- Y. LeCun et al., [Gradient-Based Learning Applied to Document Recognition](https://doi.org/10.1109/5.726791), 1998
- I. Goodfellow, Y. Bengio, A. Courville, [Deep Learning](https://www.deeplearningbook.org/), chapters 6.5 and 9
- [CS231n: Backpropagation, Intuitions](https://cs231n.github.io/optimization-2/)
- X. Glorot, Y. Bengio, [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html), 2010 (vanishing gradients)
- [Day 3, section 8](../Day-3/README.md#8-backpropagation-in-a-cnn): the one-page version
