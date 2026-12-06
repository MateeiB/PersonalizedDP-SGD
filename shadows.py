"""Train shadow models for LiRA
python shadows.py --config configs/mnist.yaml --num 16                  (for the no-DP target)
python shadows.py --config configs/mnist_dp.yaml --epsilon 1 --num 16   (for the eps=1 target)

Each shadow model is trained with exactly the same recipe as the target (same config),
but on its own random half of the MNIST training set. So every point is IN for about half
of the shadows and OUT for the other half.
"""

import argparse
import copy

import numpy as np
import yaml
from torch.utils.data import DataLoader

from src.attacks import SHADOWS_DIR, compute_logit_scores
from src.data import get_data, load_mnist
from src.models import get_model
from src.train import train
from src.utils import get_device, get_logger, load_config, set_seed

# shadow k uses seed 1000 + k: a different split from the target (seed 42) and from every other shadow
SHADOW_SEED = 1000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mnist.yaml")
    parser.add_argument("--epsilon", type=float, default=None, help="override dp.epsilon from the config")
    parser.add_argument("--num", type=int, default=16, help="number of shadow models")
    args = parser.parse_args()

    # same naming as main.py, so attack.py finds the shadows that match each target run
    config = load_config(args.config)
    if args.epsilon is not None:
        config["dp"]["epsilon"] = args.epsilon
    if config["dp"]["enabled"]:
        config["name"] = f"{config['name']}_eps{config['dp']['epsilon']:g}"

    shadow_dir = SHADOWS_DIR / config["name"]
    shadow_dir.mkdir(parents=True, exist_ok=True)
    with open(shadow_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    log = get_logger(shadow_dir)
    device = get_device()

    # all 60,000 training points in index order: every shadow is scored on all of them
    train_set, _ = load_mnist(config["data"]["root"])
    all_points = DataLoader(train_set, batch_size=1024, shuffle=False, num_workers=0)

    for k in range(args.num):
        out_file = shadow_dir / f"shadow_{k:03d}.npz"
        if out_file.exists():
            log.info(f"shadow {k:3d}       already done, skipping")
            continue

        shadow_config = copy.deepcopy(config)
        shadow_config["seed"] = SHADOW_SEED + k
        set_seed(shadow_config["seed"])
        data = get_data(shadow_config)  # a fresh random half of the data, from the new seed
        log.info(f"shadow {k:3d}       training on {len(data['member_idx'])} points (seed {shadow_config['seed']})")

        model = get_model(config["model"]["name"]).to(device)
        model, history, epsilon = train(model, data["train_loader"], data["test_loader"], shadow_config, device, log)
        plain_model = model._module if hasattr(model, "_module") else model

        keep = np.zeros(len(train_set), dtype=bool)
        keep[data["member_idx"]] = True
        scores = compute_logit_scores(plain_model, all_points, device)
        np.savez(out_file, keep=keep, scores=scores, test_acc=history[-1]["test_acc"],
                 epsilon=np.nan if epsilon is None else epsilon)
        log.info(f"shadow {k:3d}       test acc {history[-1]['test_acc']:.4f}, saved {out_file}")


if __name__ == "__main__":
    main()