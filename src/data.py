"""Datasets and the member / non-member split.
The split indices are saved in the run folder, so attacks can reuse exactly the same split.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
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


def assign_groups(n, pdp_cfg):
    """Give EVERY point of the training set (all n, not only the members) a privacy group 0, 1, 2, ...

    The groups belong to the points, not to a model: the target and every shadow model
    look them up in the same table, so a point is always trained with the same epsilon.
    """
    if pdp_cfg["assignment"] != "random":
        raise ValueError(f"Unknown group assignment: {pdp_cfg['assignment']}")
    fractions = [g["fraction"] for g in pdp_cfg["groups"]]
    if abs(sum(fractions) - 1) > 1e-6:
        raise ValueError(f"Group fractions must add up to 1, got {sum(fractions)}")

    generator = torch.Generator().manual_seed(pdp_cfg["assignment_seed"])
    perm = torch.randperm(n, generator=generator).numpy()
    bounds = np.round(np.cumsum([0] + fractions) * n).astype(int)
    groups = np.empty(n, dtype=np.int64)
    for group, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        groups[perm[start:end]] = group
    return groups


class WithGroups(Dataset):
    """Wraps a dataset so every item is (image, label, privacy group) instead of (image, label)."""

    def __init__(self, dataset, groups):
        self.dataset = dataset
        self.groups = torch.as_tensor(groups)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        x, y = self.dataset[i]
        return x, y, self.groups[i]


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

    member_set = Subset(train_set, member_idx)
    groups = None
    if config["dp"]["enabled"] and "personalized" in config["dp"]:
        groups = assign_groups(len(train_set), config["dp"]["personalized"])
        member_set = WithGroups(member_set, groups[member_idx])  # each member brings its group along

    batch_size = config["training"]["batch_size"]
    shuffle_gen = torch.Generator().manual_seed(config["seed"])
    # num_workers=0 avoids multiprocessing problems on Windows
    train_loader = DataLoader(member_set, batch_size=batch_size,
                              shuffle=True, generator=shuffle_gen, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=1024, shuffle=False, num_workers=0)

    return {
        "train_loader": train_loader,
        "test_loader": test_loader,
        "member_idx": member_idx,
        "nonmember_idx": nonmember_idx,
        "groups": groups,
    }