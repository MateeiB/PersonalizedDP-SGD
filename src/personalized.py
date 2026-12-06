"""Personalized DP-SGD with the "Scale" method of Boenisch et al. ([11]).

Every point belongs to a privacy group p with its own budget eps_p.
All points are sampled the same way and share ONE noise level, but each point's gradient
is clipped to its group's norm C_p. A smaller C_p means the same noise covers the gradient
better, i.e. more privacy. Per group, this is exactly standard DP-SGD with noise multiplier
sigma_p = (noise std) / C_p, so each group's epsilon is accounted as in Step 2.
"""

import torch
from opacus import GradSampleModule
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier
from opacus.data_loader import DPDataLoader
from opacus.optimizers import DPOptimizer
from opacus.validators import ModuleValidator


def calibrate_scale(group_epsilons, group_shares, delta, sample_rate, steps, base_clip):
    """Find each group's clipping norm so that it ends at exactly its epsilon ([11], Scale).

    1. sigma_p: the noise multiplier standard DP-SGD would need for eps_p (Opacus's binary search)
    2. sigma_scale: one shared noise multiplier, chosen so that the average C_p (weighted by group size)
       equals base_clip, i.e. the clipping norm you would tune for normal DP-SGD
    3. C_p = sigma_scale * base_clip / sigma_p: the noise std (sigma_scale * base_clip) divided by C_p
       gives back sigma_p, so group p gets exactly the privacy of eps_p
    """
    sigmas = [get_noise_multiplier(target_epsilon=eps, target_delta=delta, sample_rate=sample_rate,
                                   steps=steps, accountant="rdp") for eps in group_epsilons]
    sigma_scale = 1.0 / sum(share / sigma for share, sigma in zip(group_shares, sigmas))
    clip_norms = [sigma_scale * base_clip / sigma for sigma in sigmas]
    return sigmas, sigma_scale, clip_norms


def group_epsilons(sigmas, sample_rate, steps, delta):
    """Privacy spent so far by each group: standard RDP accounting ([10]) with that group's sigma_p."""
    epsilons = []
    for sigma in sigmas:
        accountant = RDPAccountant()
        accountant.history = [(sigma, sample_rate, steps)]
        epsilons.append(accountant.get_epsilon(delta=delta))
    return epsilons


class PersonalizedDPOptimizer(DPOptimizer):
    """Opacus's DP optimizer, but each example is clipped to its own group's norm C_p.

    Before each step, the training loop tells it the group of every example in the batch
    (set_groups). Noise is added exactly as in Opacus: std = noise_multiplier * max_grad_norm.
    """

    def __init__(self, optimizer, *, clip_norms, **kwargs):
        super().__init__(optimizer, **kwargs)
        self.clip_norms = torch.tensor(clip_norms, dtype=torch.float32)  # one C_p per group
        self.batch_groups = None

    def set_groups(self, groups):
        self.batch_groups = groups

    def clip_and_accumulate(self):
        # Opacus clips with: factor = max_grad_norm / per_sample_norm (capped at 1).
        # For the duration of this call, max_grad_norm becomes one value PER EXAMPLE (its C_p),
        # so Opacus's own clipping code clips each example to its group's norm.
        # It is restored right after, because the noise must use the shared value.
        shared_norm = self.max_grad_norm
        if len(self.grad_samples[0]) > 0:
            device = self.grad_samples[0].device
            self.max_grad_norm = self.clip_norms.to(device)[self.batch_groups.to(device)]
        try:
            super().clip_and_accumulate()
        finally:
            self.max_grad_norm = shared_norm


def make_private_personalized(model, optimizer, train_loader, config):
    """Personalized version of make_private in train.py: same Opacus parts, per-group clipping.

    Returns the wrapped model, optimizer and data loader, plus a dict with the calibration
    (needed for logging and for per-group accounting during training).
    """
    errors = ModuleValidator.validate(model, strict=False)
    if errors:
        raise ValueError(f"Model is not compatible with Opacus: {errors}")

    dp_cfg = config["dp"]
    pdp_cfg = dp_cfg["personalized"]
    if pdp_cfg["method"] != "scale":
        raise ValueError(f"Unknown personalized DP method: {pdp_cfg['method']}")

    # Poisson sampling exactly as in Step 2: every point has the same chance q per step
    train_loader = DPDataLoader.from_data_loader(train_loader)
    sample_rate = 1 / len(train_loader)
    steps_per_epoch = len(train_loader)
    total_steps = config["training"]["epochs"] * steps_per_epoch

    # group sizes in THIS model's training set (the weights for the average clipping norm)
    groups = train_loader.dataset.groups
    counts = [int((groups == p).sum()) for p in range(len(pdp_cfg["groups"]))]
    shares = [c / len(groups) for c in counts]
    target_epsilons = [g["epsilon"] for g in pdp_cfg["groups"]]

    sigmas, sigma_scale, clip_norms = calibrate_scale(
        target_epsilons, shares, dp_cfg["delta"], sample_rate, total_steps, dp_cfg["max_grad_norm"])

    model = GradSampleModule(model)  # computes per-example gradients, as in Step 2
    optimizer = PersonalizedDPOptimizer(
        optimizer,
        clip_norms=clip_norms,
        noise_multiplier=sigma_scale,
        max_grad_norm=dp_cfg["max_grad_norm"],  # noise std = sigma_scale * c
        expected_batch_size=int(len(train_loader.dataset) * sample_rate),
    )
    setup = {"target_epsilons": target_epsilons, "counts": counts, "sigmas": sigmas,
             "sigma_scale": sigma_scale, "clip_norms": clip_norms,
             "sample_rate": sample_rate, "steps_per_epoch": steps_per_epoch}
    return model, optimizer, train_loader, setup