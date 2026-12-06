"""Membership inference attacks and how to score them.
(for now just a simple confidence attack)
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import norm
from pathlib import Path


SHADOWS_DIR = Path("shadows")


@torch.no_grad()
def compute_losses(model, loader, device):
    """Cross-entropy loss of every example in the loader"""
    model.eval()
    losses = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        losses.append(F.cross_entropy(model(x), y, reduction="none").cpu())
    return torch.cat(losses).numpy()


def evaluate_attack(scores, is_member, fprs=(0.001, 0.01)):
    """How well do the scores separate members from non-members?

    scores:    one number per example, HIGHER = "more likely a member"
    is_member: 1 for members, 0 for non-members
    Returns AUC, best balanced accuracy, and the TPR at each false positive rate in fprs ([6]).
    """
    fpr, tpr, _ = roc_curve(is_member, scores)
    results = {
        "auc": float(roc_auc_score(is_member, scores)),
        # best accuracy over all thresholds (members and non-members are 50/50)
        "best_acc": float(0.5 + 0.5 * np.max(tpr - fpr)),
    }
    for target in fprs:
        # highest TPR among thresholds whose FPR is at most the target
        results[f"tpr_at_{target:g}_fpr"] = float(np.max(tpr[fpr <= target]))
    return results

@torch.no_grad()
def compute_logit_scores(model, loader, device):
    """LiRA's score for every example: the logit-scaled confidence on the true class,
    phi = log(p / (1 - p)), with p = softmax probability of the correct label."""
    model.eval()
    scores = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        true_logit = logits.gather(1, y[:, None]).squeeze(1)
        other_logits = logits.scatter(1, y[:, None], float("-inf"))
        scores.append((true_logit - torch.logsumexp(other_logits, dim=1)).cpu())
    return torch.cat(scores).numpy()


def lira_scores(target_scores, shadow_scores, shadow_keep):
    """LiRA with a global variance
    target_scores: (n,)   phi of the target model on each of the n points
    shadow_scores: (k, n) phi of each of the k shadow models on each point
    shadow_keep:   (k, n) True where that shadow model trained on that point (IN), False = OUT
    Returns (online, offline) scores per point; higher = more likely a member.
      online:  how much more likely the target's phi is under the IN Gaussian than under the OUT one
      offline: only uses OUT shadows: how unusually high the target's phi is compared to OUT
    """
    keep = shadow_keep.astype(bool)
    n_in, n_out = keep.sum(axis=0), (~keep).sum(axis=0)

    # per point: average phi when IN and when OUT
    mu_in = (shadow_scores * keep).sum(axis=0) / np.maximum(n_in, 1)
    mu_out = (shadow_scores * ~keep).sum(axis=0) / np.maximum(n_out, 1)

    # global variance: one spread for all points, from how far shadow scores fall from their point's mean
    std_in = (shadow_scores - mu_in)[keep].std()
    std_out = (shadow_scores - mu_out)[~keep].std()

    online = norm.logpdf(target_scores, mu_in, std_in) - norm.logpdf(target_scores, mu_out, std_out)
    offline = norm.logcdf(target_scores, mu_out, std_out)
    # a point no shadow trained on has no IN estimate (with 16 shadows: about 1 point in 65,000): use offline
    online = np.where(n_in > 0, online, offline)
    return online, offline