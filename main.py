import argparse
import platform

import torch

from src.utils import apply_overrides, get_device, get_logger, load_config, make_run_dir, save_json, set_seed

from pathlib import Path

import numpy as np

from src.data import get_data, num_classes
from src.models import get_model
from src.train import train

def check_environment():
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    try:
        import torchvision
        info["torchvision"] = torchvision.__version__
    except ImportError:
        info["torchvision"] = "NOT INSTALLED"
    try:
        import opacus
        info["opacus"] = opacus.__version__
    except ImportError:
        info["opacus"] = "NOT INSTALLED"
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mnist.yaml")
    parser.add_argument("--epsilon", type=float, default=None, help="override dp.epsilon from the config")
    args = parser.parse_args()

    config = apply_overrides(load_config(args.config), args.epsilon)

    set_seed(config["seed"])
    run_dir = make_run_dir(config)
    log = get_logger(run_dir)

    info = check_environment()
    for key, value in info.items():
        log.info(f"{key:15s} {value}")
    log.info(f"device          {get_device()}")
    log.info(f"config          {args.config} (name: {config['name']}, seed: {config['seed']})")
    log.info(f"run folder      {run_dir}")

    save_json(info, run_dir / "environment.json")

    if not info["cuda_available"]:
        log.info("Note: no GPU found. MNIST works on CPU, but LiRA and CIFAR will be slow.")
    if config["dp"]["enabled"] and info["opacus"] == "NOT INSTALLED":
        raise ImportError("DP-SGD needs opacus: pip install -r requirements.txt")

    data = get_data(config)
    np.save(run_dir / "member_idx.npy", data["member_idx"])
    np.save(run_dir / "nonmember_idx.npy", data["nonmember_idx"])
    if data["groups"] is not None:
        np.save(run_dir / "groups.npy", data["groups"])  # privacy group of every training point
    log.info(f"data            {len(data['member_idx'])} members, {len(data['nonmember_idx'])} non-members, "
             f"{len(data['test_loader'].dataset)} test")

    device = get_device()
    model = get_model(config["model"]["name"], num_classes(config["data"]["dataset"])).to(device)
    model, history, epsilon = train(model, data["train_loader"], data["test_loader"], config, device, log)

    save_json({"final_test_acc": history[-1]["test_acc"], "epsilon": epsilon,
               "delta": config["dp"]["delta"] if config["dp"]["enabled"] else None,
               "history": history}, run_dir / "results.json")

    plain_model = model._module if hasattr(model, "_module") else model
    ckpt_dir = Path(config["output"]["checkpoints_dir"]) / run_dir.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(plain_model.state_dict(), ckpt_dir / "model.pt")

    log.info(f"final test acc  {history[-1]['test_acc']:.4f}")
    if isinstance(epsilon, list):
        log.info(f"privacy spent   eps per group {' / '.join(f'{e:.3f}' for e in epsilon)} at delta {config['dp']['delta']}")
    elif epsilon is not None:
        log.info(f"privacy spent   eps {epsilon:.3f} at delta {config['dp']['delta']}")
    log.info(f"model saved     {ckpt_dir / 'model.pt'}")


if __name__ == "__main__":
    main()