"""Training and evaluation"""

import torch
import torch.nn as nn


def make_optimizer(model, train_cfg):
    """Create the optimizer named in the config."""
    if train_cfg["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=train_cfg["lr"], momentum=train_cfg["momentum"])
    raise ValueError(f"Unknown optimizer: {train_cfg['optimizer']}")


def make_private(model, optimizer, train_loader, config):
    """Turn normal training into DP-SGD with Opacus.

    Opacus finds the noise level sigma so that, after all epochs, the total privacy
    cost is exactly the target epsilon (at the given delta), using the RDP accountant.
    It also switches the data loader to Poisson sampling, which the privacy analysis assumes.
    """
    from opacus import PrivacyEngine
    from opacus.validators import ModuleValidator

    errors = ModuleValidator.validate(model, strict=False)
    if errors:
        raise ValueError(f"Model is not compatible with Opacus: {errors}")

    dp_cfg = config["dp"]
    engine = PrivacyEngine(accountant="rdp")
    model, optimizer, train_loader = engine.make_private_with_epsilon(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        target_epsilon=dp_cfg["epsilon"],
        target_delta=dp_cfg["delta"],
        epochs=config["training"]["epochs"],
        max_grad_norm=dp_cfg["max_grad_norm"],
    )
    return engine, model, optimizer, train_loader


def _train_batches(model, loader, optimizer, device):
    """The actual loop over batches. Returns (average loss, accuracy)."""
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total_loss, correct, count = 0.0, 0, 0
    for batch in loader:
        x, y = batch[0], batch[1]
        if len(y) == 0:  # Poisson sampling can give an empty batch
            continue
        if len(batch) == 3:  # personalized DP: each example's group decides its clipping norm
            optimizer.set_groups(batch[2])
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (out.argmax(dim=1) == y).sum().item()
        count += len(y)
    return total_loss / max(count, 1), correct / max(count, 1)


def train_one_epoch(model, loader, optimizer, device, physical_batch_size=None):
    """One pass over the training data.

    With DP, the logical batch (the "lot") may not fit on the GPU, so Opacus's
    BatchMemoryManager splits it into smaller physical batches. Noise is still
    added once per logical batch, so the privacy accounting is unchanged.
    """
    if physical_batch_size is None:
        return _train_batches(model, loader, optimizer, device)
    from opacus.utils.batch_memory_manager import BatchMemoryManager
    with BatchMemoryManager(data_loader=loader, max_physical_batch_size=physical_batch_size,
                            optimizer=optimizer) as memory_safe_loader:
        return _train_batches(model, memory_safe_loader, optimizer, device)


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
    """Train for the number of epochs in the config, with or without DP.

    Returns (model, history, epsilon). With DP, model is the Opacus-wrapped model
    and epsilon is the privacy actually spent; without DP, epsilon is None.
    """
    optimizer = make_optimizer(model, config["training"])
    dp_enabled = config["dp"]["enabled"]
    personalized = dp_enabled and "personalized" in config["dp"]
    engine, setup, physical_batch_size = None, None, None
    if personalized:
        from src.personalized import make_private_personalized
        model, optimizer, train_loader, setup = make_private_personalized(model, optimizer, train_loader, config)
        physical_batch_size = config["training"]["physical_batch_size"]
        log.info(f"personalized    Scale: shared noise multiplier {setup['sigma_scale']:.3f} "
                 f"(noise std {setup['sigma_scale'] * config['dp']['max_grad_norm']:.3f}), delta {config['dp']['delta']}")
        for p, eps in enumerate(setup["target_epsilons"]):
            log.info(f"  group {p}       target eps {eps:g}  {setup['counts'][p]:6d} points  "
                     f"clip C_p {setup['clip_norms'][p]:.3f}  (acts like sigma {setup['sigmas'][p]:.3f})")
    elif dp_enabled:
        engine, model, optimizer, train_loader = make_private(model, optimizer, train_loader, config)
        physical_batch_size = config["training"]["physical_batch_size"]
        log.info(f"DP-SGD          target eps {config['dp']['epsilon']}, delta {config['dp']['delta']}, "
                 f"C {config['dp']['max_grad_norm']}, noise sigma {optimizer.noise_multiplier:.3f}")

    history = []
    epsilon = None
    for epoch in range(1, config["training"]["epochs"] + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device, physical_batch_size)
        test_loss, test_acc = evaluate(model, test_loader, device)
        row = {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
               "test_loss": test_loss, "test_acc": test_acc}
        msg = (f"epoch {epoch:3d}  train loss {train_loss:.4f}  acc {train_acc:.4f}  |  "
               f"test loss {test_loss:.4f}  acc {test_acc:.4f}")
        if personalized:
            from src.personalized import group_epsilons
            epsilon = group_epsilons(setup["sigmas"], setup["sample_rate"],
                                     epoch * setup["steps_per_epoch"], config["dp"]["delta"])
            row["epsilon"] = epsilon
            msg += "  |  eps " + " / ".join(f"{e:.3f}" for e in epsilon)
        elif dp_enabled:
            epsilon = engine.get_epsilon(config["dp"]["delta"])
            row["epsilon"] = epsilon
            msg += f"  |  eps {epsilon:.3f}"
        history.append(row)
        log.info(msg)
    return model, history, epsilon