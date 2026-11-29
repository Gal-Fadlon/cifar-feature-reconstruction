# What survives a single convolutional channel?

A CIFAR-10 classifier compresses a 32 × 32 color image into a stack of feature maps. Its ten class scores say which label it prefers, but reveal little about which parts of the image a channel preserves. This experiment makes the representation visible by training a decoder alongside the classifier, then selectively removing channels and asking the same decoder to recover the image.

![Encoder and decoder tensor sizes with the two pool-index routes and the separate classification head](assets/architecture.svg)

## One encoder, two learning signals

Each 5 × 5 convolution is followed by ReLU and 2 × 2 max pooling. The first pooled tensor has shape **6 × 14 × 14**, the second **16 × 5 × 5**. From that second tensor, one path flattens 400 values and projects through 120 and 84 units to ten class logits. The other uses two stages of max unpooling and transposed convolution to recover the RGB image.

A pooling switch records **where** each winning activation came from. The matching unpool operation places that activation back at the recorded spatial location. The transposed convolution then learns how to turn the sparse map into a denser reconstruction. The switches carry spatial information alongside the features, which matters when interpreting a single-channel image.

Training uses SGD with momentum 0.9 and learning rate 0.001. The objective is class cross entropy plus twice the mean squared pixel error on images normalized to [−1, 1]. The historical 20-epoch experiment reported **60% test classification error**. The coarse color and shape in its reconstructions survived even when the class prediction was wrong often enough to limit the model's usefulness as a classifier.

![Input images paired with full-network reconstructions from the original experiment](assets/reconstruction.png)

## Reading the channel ablation

Keep one pooled channel, set every other channel at that depth to zero, and run the remaining network with its learned weights. The original comparison used both a training image and a held-out image. In the training bird example below, channel 3 retains a recognizable bird silhouette and channel 5 emphasizes the diagonal perch. These are observations about this image. They do not establish that either channel is a general-purpose bird or perch detector.

![Six reconstructions of the same training bird, each retaining one of the six first-layer channels](assets/bird-channel-probes.png)

The [model](src/model.py) can mask either pooling depth. The [runner](src/train.py) uses the first test image and writes **layer-1.png** and **layer-2.png** under `outputs/`. Each grid begins with the input and full reconstruction, followed by all six or sixteen single-channel reconstructions in channel order.

## Getting started

Use Python 3.11. The first run downloads CIFAR-10 and uses CUDA when available. After training, the runner saves two grids under outputs. Each starts with the input and its full reconstruction, followed by one reconstruction per retained channel.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/train.py --epochs 20
```
