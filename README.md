# What survives a single convolutional channel?

## The problem

A CIFAR-10 classifier compresses a 32 × 32 color image into a stack of feature maps. Its ten class scores say which label it prefers, but reveal little about which parts of the image a channel preserves. This experiment makes the representation visible by training a decoder alongside the classifier, then selectively removing channels and asking the same decoder to recover the image.

The question has three parts. First learn to assign an object category to a tiny color image. Next ask the same encoder to retain enough spatial information to rebuild the input. Finally, with the trained weights fixed, change only which channels are available to the decoder and inspect how its output changes. The class label is the target for the first task. The input image itself supplies a dense target for the second. The third is an intervention on the model and has no separate training labels.

This matters for interpretation because a visually striking activation map says where a filter responds, but it is hard to infer from that map whether the response carries color, position, texture or object shape. Rendering a restricted representation back in RGB gives a reader a common frame of reference. The conclusion is necessarily local to the chosen image, layer, channel and decoder.

## Encoder, classifier and reconstruction decoder

![Encoder and decoder tensor sizes with the two pool-index routes and the separate classification head](assets/architecture.svg)

## One encoder, two learning signals

Each 5 × 5 convolution is followed by ReLU and 2 × 2 max pooling. The first pooled tensor has shape **6 × 14 × 14**, the second **16 × 5 × 5**. From that second tensor, one path flattens 400 values and projects through 120 and 84 units to ten class logits. The other uses two stages of max unpooling and transposed convolution to recover the RGB image.

A pooling switch records **where** each winning activation came from. The matching unpool operation places that activation back at the recorded spatial location. The transposed convolution then learns how to turn the sparse map into a denser reconstruction. The switches carry spatial information alongside the features, which matters when interpreting a single-channel image.

Training uses SGD with momentum 0.9 and learning rate 0.001. The objective is class cross entropy plus twice the mean squared pixel error on images normalized to [−1, 1]. The historical 20-epoch experiment reported **60% test classification error**. The coarse color and shape in its reconstructions survived even when the class prediction was wrong often enough to limit the model's usefulness as a classifier.

![Input images paired with full-network reconstructions from the original experiment](assets/reconstruction.png)

### Following a 32-pixel image through the network

| Operation | Output per image | Information passed onward |
| --- | --- | --- |
| First valid convolution and ReLU | 6 × 28 × 28 | Local responses to 5 × 5 RGB neighborhoods. |
| First max pool | 6 × 14 × 14 | One value and one winning location per pooling window. |
| Second valid convolution and ReLU | 16 × 10 × 10 | Responses combining the first layer's channels. |
| Second max pool | 16 × 5 × 5 | A 400-value tensor shared by both output paths, plus a second set of locations. |
| Reverse the two stages | 16 × 10 × 10 → 6 × 14 × 14 → 6 × 28 × 28 → 3 × 32 × 32 | Alternate unpooling with learned transposed convolutions, matching the saved switches at each scale. |

By parameter count, much of this small network lives in the classification head. The encoder convolutions have 2,872 trainable parameters including biases. The two decoder convolutions have 2,859 and the dense classification stack has 59,134. The decoder has its own learned weights. Reversing the order of spatial operations gives the right output dimensions, but it cannot mathematically invert max pooling because non-winning activations were discarded.

The joint objective also makes a concrete trade-off. Cross entropy rewards separation of the correct class from nine alternatives. Pixel MSE rewards putting the correct color at each spatial location, including background pixels that may be irrelevant to the label. A favorable reconstruction can coexist with weak class separation. An object that occupies only a small part of the frame contributes only part of the image-wide mean squared error.

## Reading the channel ablation

Keep one pooled channel, set every other channel at that depth to zero, and run the remaining network with its learned weights. The original comparison used both a training image and a held-out image. In the training bird example below, channel 3 retains a recognizable bird silhouette and channel 5 emphasizes the diagonal perch. These are observations about this image. They do not establish that either channel is a general-purpose bird or perch detector.

![Six reconstructions of the same training bird, each retaining one of the six first-layer channels](assets/bird-channel-probes.png)

The [model](src/model.py) can mask either pooling depth. The [runner](src/train.py) uses the first test image and writes **layer-1.png** and **layer-2.png** under `outputs/`. Each grid begins with the input and full reconstruction, followed by all six or sixteen single-channel reconstructions in channel order.

### Comparing the first and second pooled layers

A mask at the first pooling layer changes the input to the second convolution. That can change both the values of the deeper features and which locations win the second pool. A mask at the second pooling layer instead leaves both sets of switches calculated on the ordinary forward pass and removes fifteen of the sixteen deep feature channels. These two experiments answer slightly different questions about information flow, so the colors and shapes in their output panels need to be interpreted at the depth where the intervention occurred.

To read a generated grid, first compare the untouched image to the full reconstruction. A detail missing from the full reconstruction was already lost somewhere on the ordinary path. Then compare each masked image against that full reconstruction. A contour that remains visible is recoverable from the retained signals and switches for that image. A contour that disappears may depend on interactions among channels. Because downstream stages include nonlinear operations and biases, adding the individual reconstructed images is not expected to reproduce the unmasked reconstruction.

## Getting started

Use Python 3.11. The first run downloads CIFAR-10 and uses CUDA when available. After training, the runner saves two grids under outputs. Each starts with the input and its full reconstruction, followed by one reconstruction per retained channel.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/train.py --epochs 20
```
