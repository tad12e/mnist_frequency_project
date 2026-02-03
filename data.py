import torch
from torchvision import datasets, transforms
from filters import lowpass, highpass
import numpy as np

def get_mnist(train=True):
    return datasets.MNIST(
        root="./data",
        train=train,
        download=True,
        transform=transforms.ToTensor()
    )

def apply_filter(dataset, filter_type=None, radius=6):
    X, y = [], []
    for img, label in dataset:
        img_np = img.squeeze().numpy()
        if filter_type == "low":
            img_np = lowpass(img_np, radius)
        elif filter_type == "high":
            img_np = highpass(img_np, radius)
        X.append(torch.tensor(img_np).unsqueeze(0))
        y.append(label)
    return torch.stack(X), torch.tensor(y)
