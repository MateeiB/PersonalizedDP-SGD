"""Membership inference attacks and how to score them.
(for now just a simple confidence attack)
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve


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