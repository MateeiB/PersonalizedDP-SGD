"""Datasets and the member / non-member split.
The split indices are saved in the run folder, so attacks can reuse exactly the same split.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Standard MNIST normalization (mean and std of the training images)
MNIST_MEAN, MNIST_STD = 0.1307, 0.3081


def load_mnist(root):
    """Download and load the MNIST train and test sets."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ])
    train = datasets.MNIST(root, train=True, download=True, transform=transform)
    test = datasets.MNIST(root, train=False, download=True, transform=transform)
    return train, test


def split_members(n, member_fraction, seed):
    """Randomly split into members and non-members."""
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=generator).numpy()
    n_members = int(n * member_fraction)
    return np.sort(perm[:n_members]), np.sort(perm[n_members:])


def get_data(config):
    """Build the data loaders for one run.

    Returns a dict with:
      train_loader: members only (what the model trains on)
      test_loader:  the official test set (for accuracy)
      member_idx, nonmember_idx: indices into the training set
    """
    data_cfg = config["data"]
    if data_cfg["dataset"] != "mnist":
        raise ValueError(f"Unknown dataset: {data_cfg['dataset']}")

    train_set, test_set = load_mnist(data_cfg["root"])
    member_idx, nonmember_idx = split_members(len(train_set), data_cfg["member_fraction"], config["seed"])

    batch_size = config["training"]["batch_size"]
    shuffle_gen = torch.Generator().manual_seed(config["seed"])
    # num_workers=0 avoids multiprocessing problems on Windows
    train_loader = DataLoader(Subset(train_set, member_idx), batch_size=batch_size,
                              shuffle=True, generator=shuffle_gen, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=1024, shuffle=False, num_workers=0)

    return {
        "train_loader": train_loader,
        "test_loader": test_loader,
        "member_idx": member_idx,
        "nonmember_idx": nonmember_idx,
    }