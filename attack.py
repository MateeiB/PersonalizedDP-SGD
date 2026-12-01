"""Run membership inference attacks on trained models.
    python attack.py --run results/<run folder>
    python attack.py --run results/<run A> results/<run B> ...     (several runs at once)
    python attack.py --run "results/*"                              (every run in results/)

For each run it loads the saved model and member / non-member split, attacks every point,
and saves to that run's folder:
    attack_results.json   the attack metrics (AUC, best accuracy, TPR at low FPR)
    attack_scores.npz     the per-example losses (needed later for RQ3: which points are vulnerable)
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.attacks import compute_losses, evaluate_attack
from src.data import load_mnist
from src.models import get_model
from src.utils import get_device, get_logger, load_config, save_json


def attack_run(run_dir, device):
    run_dir = Path(run_dir)
    config = load_config(run_dir / "config.yaml")
    log = get_logger(run_dir)  # appends to the run's log.txt

    # the exact split this model was trained with
    member_idx = np.load(run_dir / "member_idx.npy")
    nonmember_idx = np.load(run_dir / "nonmember_idx.npy")

    # the trained model
    model = get_model(config["model"]["name"]).to(device)
    ckpt = Path(config["output"]["checkpoints_dir"]) / run_dir.name / "model.pt"
    model.load_state_dict(torch.load(ckpt, map_location=device))

    # loss of every member and non-member (no shuffling, so the order matches the indices)
    train_set, _ = load_mnist(config["data"]["root"])
    losses = {}
    for name, idx in (("member", member_idx), ("nonmember", nonmember_idx)):
        loader = DataLoader(Subset(train_set, idx), batch_size=1024, shuffle=False, num_workers=0)
        losses[name] = compute_losses(model, loader, device)

    # loss attack: lower loss = more likely a member, so the score is -loss
    all_losses = np.concatenate([losses["member"], losses["nonmember"]])
    is_member = np.concatenate([np.ones(len(member_idx)), np.zeros(len(nonmember_idx))])
    results = {"loss_attack": evaluate_attack(-all_losses, is_member),
               "mean_loss_member": float(losses["member"].mean()),
               "mean_loss_nonmember": float(losses["nonmember"].mean())}

    save_json(results, run_dir / "attack_results.json")
    np.savez(run_dir / "attack_scores.npz",
             member_idx=member_idx, nonmember_idx=nonmember_idx,
             member_loss=losses["member"], nonmember_loss=losses["nonmember"])

    r = results["loss_attack"]
    log.info(f"loss attack     AUC {r['auc']:.4f}  best acc {r['best_acc']:.4f}  "
             f"TPR@1%FPR {r['tpr_at_0.01_fpr']:.4f}  TPR@0.1%FPR {r['tpr_at_0.001_fpr']:.4f}")
    log.info(f"mean loss       members {results['mean_loss_member']:.4f}  "
             f"non-members {results['mean_loss_nonmember']:.4f}")
    return config["name"], r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", nargs="+", required=True, help="one or more run folders in results/")
    args = parser.parse_args()

    # expand patterns like "results/*" ourselves (the Windows terminal does not do it)
    run_dirs = sorted(d for pattern in args.run for d in (glob.glob(pattern) or [pattern]))

    device = get_device()
    summary = [attack_run(run_dir, device) for run_dir in run_dirs]

    # side-by-side summary when attacking several runs
    if len(summary) > 1:
        print(f"\n{'run':35s} {'AUC':>7s} {'best acc':>9s} {'TPR@1%':>8s} {'TPR@0.1%':>9s}")
        for name, r in summary:
            print(f"{name:35s} {r['auc']:7.4f} {r['best_acc']:9.4f} "
                  f"{r['tpr_at_0.01_fpr']:8.4f} {r['tpr_at_0.001_fpr']:9.4f}")


if __name__ == "__main__":
    main()