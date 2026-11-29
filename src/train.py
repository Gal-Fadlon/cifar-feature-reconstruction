"""Train and visualize a CIFAR-10 reconstruction classifier."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

from model import ReconstructionNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    torch.manual_seed(1234)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    train = datasets.CIFAR10('data', train=True, transform=transform, download=True)
    test = datasets.CIFAR10('data', train=False, transform=transform, download=True)
    model = ReconstructionNet().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    for epoch in range(args.epochs):
        model.train()
        for images, labels in DataLoader(train, batch_size=args.batch_size, shuffle=True):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits, decoded = model(images)
            loss = F.cross_entropy(logits, labels) + 2 * F.mse_loss(decoded, images)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            correct = 0
            for images, labels in DataLoader(test, batch_size=128):
                logits, _ = model(images.to(device))
                correct += (logits.argmax(1).cpu() == labels).sum().item()
        print(f'Epoch {epoch+1} | test accuracy {correct/len(test):.2%}', flush=True)
    out = Path('outputs')
    out.mkdir(exist_ok=True)
    with torch.no_grad():
        image = test[0][0].unsqueeze(0).to(device)
        for layer, channels in [('1', 6), ('2', 16)]:
            decoded = [model(image, layer, i)[1] for i in range(1, channels + 1)]
            save_image((torch.cat([image, model(image)[1], *decoded]) + 1) / 2,
                       out / f'layer-{layer}.png', nrow=6)


if __name__ == '__main__':
    main()
