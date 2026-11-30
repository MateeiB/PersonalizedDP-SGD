"""Training and evaluation"""

import torch
import torch.nn as nn


def make_optimizer(model, train_cfg):
    """Create the optimizer named in the config."""
    if train_cfg["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=train_cfg["lr"], momentum=train_cfg["momentum"])
    raise ValueError(f"Unknown optimizer: {train_cfg['optimizer']}")


def train_one_epoch(model, loader, optimizer, device):
    """One pass over the training data. Returns (average loss, accuracy)."""
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total_loss, correct, count = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (out.argmax(dim=1) == y).sum().item()
        count += len(y)
    return total_loss / count, correct / count


@torch.no_grad()
def evaluate(model, loader, device):
    """Loss and accuracy on a dataset, without updating the model."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss, correct, count = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        total_loss += loss_fn(out, y).item()
        correct += (out.argmax(dim=1) == y).sum().item()
        count += len(y)
    return total_loss / count, correct / count


def train(model, train_loader, test_loader, config, device, log):
    """Train for the number of epochs in the config. Returns the per-epoch history."""
    optimizer = make_optimizer(model, config["training"])
    history = []
    for epoch in range(1, config["training"]["epochs"] + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "test_loss": test_loss, "test_acc": test_acc})
        log.info(f"epoch {epoch:3d}  train loss {train_loss:.4f}  acc {train_acc:.4f}  |  "
                 f"test loss {test_loss:.4f}  acc {test_acc:.4f}")
    return history