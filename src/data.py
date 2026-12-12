"""Datasets and the member / non-member split.
The split indices are saved in the run folder, so attacks can reuse exactly the same split.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

DATASETS = {
    "mnist": {"num_classes": 10, "torchvision": datasets.MNIST,
              "mean": (0.1307,), "std": (0.3081,)},
    "cifar10": {"num_classes": 10, "torchvision": datasets.CIFAR10,
                "mean": (0.4914, 0.4822, 0.4465), "std": (0.2470, 0.2435, 0.2616)},
    "cifar100": {"num_classes": 100, "torchvision": datasets.CIFAR100,
                 "mean": (0.5071, 0.4865, 0.4409), "std": (0.2673, 0.2564, 0.2762)},
}


def num_classes(name):
    """Number of classes of a dataset (the size of the model's output layer)."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}")
    return DATASETS[name]["num_classes"]


def load_dataset(name, root):
    """Load the train and test sets of a dataset (downloaded the first time)."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}")
    info = DATASETS[name]
    if "load" in info:  # a dataset with its own loader function
        return info["load"](root)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(info["mean"], info["std"]),
    ])
    train = info["torchvision"](root, train=True, download=True, transform=transform)
    test = info["torchvision"](root, train=False, download=True, transform=transform)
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
    train_set, test_set = load_dataset(data_cfg["dataset"], data_cfg["root"])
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