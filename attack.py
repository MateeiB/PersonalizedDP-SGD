"""Run membership inference attacks on trained models. Run from the project folder:
    python attack.py --run results/<run folder>
    python attack.py --run results/<run A> results/<run B> ...     (several runs at once)
    python attack.py --run "results/*"                              (every run in results/)

For each run it loads the saved model and member / non-member split and attacks every point:
    loss attack   always (Step 3)
    LiRA          if shadow models for this run's recipe exist in shadows/<run name>/ (make them with shadows.py)
For personalized DP runs (they have groups.npy), every attack is also evaluated per privacy group (Step 6).
It saves to that run's folder:
    attack_results.json   the attack metrics (AUC, best accuracy, TPR at low FPR)
    attack_scores.npz     the per-example scores (needed later for RQ3: which points are vulnerable)
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.attacks import SHADOWS_DIR, compute_logit_scores, compute_losses, evaluate_attack, lira_scores
from src.data import load_dataset, num_classes
from src.models import get_model
from src.utils import get_device, get_logger, load_config, save_json


def load_shadows(shadow_dir):
    """Stack all saved shadow models of one recipe: scores (k, n) and keep (k, n)."""
    files = sorted(shadow_dir.glob("shadow_*.npz"))
    if not files:
        return None, None
    shadows = [np.load(f) for f in files]
    return np.stack([s["scores"] for s in shadows]), np.stack([s["keep"] for s in shadows])


def attack_run(run_dir, device):
    run_dir = Path(run_dir)
    config = load_config(run_dir / "config.yaml")
    log = get_logger(run_dir)  # appends to the run's log.txt

    # the exact split this model was trained with
    member_idx = np.load(run_dir / "member_idx.npy")
    nonmember_idx = np.load(run_dir / "nonmember_idx.npy")
    is_member = np.concatenate([np.ones(len(member_idx)), np.zeros(len(nonmember_idx))])

    # the trained model
    model = get_model(config["model"]["name"], num_classes(config["data"]["dataset"])).to(device)
    ckpt = Path(config["output"]["checkpoints_dir"]) / run_dir.name / "model.pt"
    model.load_state_dict(torch.load(ckpt, map_location=device))
    train_set, _ = load_dataset(config["data"]["dataset"], config["data"]["root"])

    # --- loss attack: lower loss = more likely a member, so the score is -loss ---
    losses = {}
    for name, idx in (("member", member_idx), ("nonmember", nonmember_idx)):
        loader = DataLoader(Subset(train_set, idx), batch_size=1024, shuffle=False, num_workers=0)
        losses[name] = compute_losses(model, loader, device)
    all_losses = np.concatenate([losses["member"], losses["nonmember"]])
    combined = {"loss_attack": -all_losses}  # every attack's score per point, members first (for the per-group split)
    results = {"loss_attack": evaluate_attack(-all_losses, is_member),
               "mean_loss_member": float(losses["member"].mean()),
               "mean_loss_nonmember": float(losses["nonmember"].mean())}
    saved_scores = {"member_idx": member_idx, "nonmember_idx": nonmember_idx,
                    "member_loss": losses["member"], "nonmember_loss": losses["nonmember"]}

    # --- LiRA, if there are shadow models trained with the same recipe ---
    shadow_dir = SHADOWS_DIR / config["name"]
    shadow_scores, shadow_keep = load_shadows(shadow_dir)
    if shadow_scores is None:
        log.info(f"LiRA            skipped: no shadow models in {shadow_dir} (make them with shadows.py)")
    else:
        all_points = DataLoader(train_set, batch_size=1024, shuffle=False, num_workers=0)
        target_scores = compute_logit_scores(model, all_points, device)  # all 60,000 points, in index order
        online, offline = lira_scores(target_scores, shadow_scores, shadow_keep)
        results["num_shadows"] = len(shadow_scores)
        for name, score in (("lira_online", online), ("lira_offline", offline)):
            combined[name] = np.concatenate([score[member_idx], score[nonmember_idx]])
            results[name] = evaluate_attack(combined[name], is_member)
            saved_scores[f"member_{name}"] = score[member_idx]
            saved_scores[f"nonmember_{name}"] = score[nonmember_idx]

    # Personalized DP runs, evaluate every attack separately per privacy group ---
    # (group p's members against group p's non-members, so each group is compared like with like)
    groups_file = run_dir / "groups.npy"
    if groups_file.exists():
        groups = np.load(groups_file)
        point_groups = np.concatenate([groups[member_idx], groups[nonmember_idx]])
        saved_scores["member_group"] = groups[member_idx]
        saved_scores["nonmember_group"] = groups[nonmember_idx]
        results["per_group"] = {}
        for p, group_cfg in enumerate(config["dp"]["personalized"]["groups"]):
            in_group = point_groups == p
            results["per_group"][str(p)] = {
                "epsilon": group_cfg["epsilon"],
                "members": int(is_member[in_group].sum()),
                "nonmembers": int((1 - is_member[in_group]).sum()),
                **{a: evaluate_attack(combined[a][in_group], is_member[in_group]) for a in combined},
            }

    save_json(results, run_dir / "attack_results.json")
    np.savez(run_dir / "attack_scores.npz", **saved_scores)

    attacks = [a for a in ("loss_attack", "lira_online", "lira_offline") if a in results]
    for a in attacks:
        r = results[a]
        log.info(f"{a:15s} AUC {r['auc']:.4f}  best acc {r['best_acc']:.4f}  "
                 f"TPR@1%FPR {r['tpr_at_0.01_fpr']:.4f}  TPR@0.1%FPR {r['tpr_at_0.001_fpr']:.4f}")
    if "num_shadows" in results:
        log.info(f"LiRA            used {results['num_shadows']} shadow models from {shadow_dir}")
    rows = [(config["name"], a, results[a]) for a in attacks]

    for p, g in results.get("per_group", {}).items():
        log.info(f"group {p} (eps {g['epsilon']:g})   {g['members']} members, {g['nonmembers']} non-members")
        for a in attacks:
            r = g[a]
            log.info(f"  {a:13s} AUC {r['auc']:.4f}  best acc {r['best_acc']:.4f}  "
                     f"TPR@1%FPR {r['tpr_at_0.01_fpr']:.4f}  TPR@0.1%FPR {r['tpr_at_0.001_fpr']:.4f}")
            rows.append((f"{config['name']} [g{p} eps{g['epsilon']:g}]", a, r))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", nargs="+", required=True, help="one or more run folders in results/")
    args = parser.parse_args()

    # expand patterns like "results/*" ourselves (the Windows terminal does not do it)
    run_dirs = sorted(d for pattern in args.run for d in (glob.glob(pattern) or [pattern]))

    device = get_device()
    summary = [row for run_dir in run_dirs for row in attack_run(run_dir, device)]

    # side-by-side summary of every run and attack
    print(f"\n{'run':40s} {'attack':13s} {'AUC':>7s} {'best acc':>9s} {'TPR@1%':>8s} {'TPR@0.1%':>9s}")
    for name, attack, r in summary:
        print(f"{name:40s} {attack:13s} {r['auc']:7.4f} {r['best_acc']:9.4f} "
              f"{r['tpr_at_0.01_fpr']:8.4f} {r['tpr_at_0.001_fpr']:9.4f}")


if __name__ == "__main__":
    main()