# What does a convolutional channel retain?

A CIFAR-10 classifier learns features that distinguish classes. This project gives those features a second job. A decoder attempts to reconstruct the input, making it possible to inspect what remains when all but one channel is suppressed.

![Original CIFAR-10 images paired with reconstructions from the trained network](assets/reconstruction.png)

## Architecture

Two 5 × 5 convolutions produce six and sixteen feature maps. Max pooling saves the winning locations at both depths. The classification head maps the pooled representation to ten logits. The decoder uses those same locations for max unpooling, then transposed convolutions recover a 32 × 32 RGB image.

The encoder is trained jointly with both heads using cross entropy plus twice the mean pixel reconstruction error. The probe preserves one channel at a time and decodes through the same learned weights.

## Results

The original 20-epoch run reported **60% classification error**. Its reconstructions preserve large color regions and silhouettes while smoothing fine detail. Both outputs matter when interpreting the channel probes. Recognizable reconstructions alone give little information about whether a classifier can distinguish similar classes.

## Getting started

Use Python 3.11. The first run downloads CIFAR-10 and uses CUDA when available. After training, the runner saves two grids under outputs. Each starts with the input and its full reconstruction, followed by one reconstruction per retained channel.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/train.py --epochs 20
```
