"""MNIST data loading utilities.

MNIST ships with torchvision and downloads automatically on first run
(~11 MB). The `subset_size` argument lets us train on a controlled
fraction of the data for the scaling experiment.
"""
from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


def get_mnist_loaders(batch_size: int = 128, data_dir: str = "./data",
                      binarize: bool = True,
                      subset_size: Optional[int] = None,
                      num_workers: int = 2,
                      seed: int = 42) -> Tuple[DataLoader, DataLoader]:
    """Return (train_loader, test_loader) for MNIST.

    Args:
        batch_size: Mini-batch size.
        data_dir: Where to download/cache MNIST.
        binarize: If True, threshold pixels at 0.5. Standard preprocessing
            for the Bernoulli-likelihood VAE.
        subset_size: If set, use a random subset of the training set with
            this many samples. Used for the O(N) scaling experiment.
        num_workers: DataLoader worker processes.
        seed: Seed for the random subset selection.
    """
    transform_list = [transforms.ToTensor()]
    if binarize:
        transform_list.append(transforms.Lambda(lambda x: (x > 0.5).float()))
    transform = transforms.Compose(transform_list)

    train_set: Dataset = datasets.MNIST(data_dir, train=True, download=True,
                                        transform=transform)
    test_set: Dataset = datasets.MNIST(data_dir, train=False, download=True,
                                       transform=transform)

    if subset_size is not None:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(train_set), generator=g)[:subset_size]
        train_set = Subset(train_set, idx.tolist())

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader


def flatten(x: torch.Tensor) -> torch.Tensor:
    """Flatten MNIST images from (B, 1, 28, 28) to (B, 784)."""
    return x.view(x.size(0), -1)
