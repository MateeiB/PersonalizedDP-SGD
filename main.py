import argparse
import platform

import torch

from src.utils import get_device, get_logger, load_config, make_run_dir, save_json, set_seed

from pathlib import Path

import numpy as np

from src.data import get_data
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
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["seed"])
    run_dir = make_run_dir(config, args.config)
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
    if "NOT INSTALLED" in (info["torchvision"], info["opacus"]):
        log.info("Note: install the missing packages with: pip install -r requirements.txt")

    if config["dp"]["enabled"]:
        raise NotImplementedError("DP-SGD is added in Step 2; set dp.enabled: false for now.")
    data = get_data(config)
    np.save(run_dir / "member_idx.npy", data["member_idx"])
    np.save(run_dir / "nonmember_idx.npy", data["nonmember_idx"])
    log.info(f"data            {len(data['member_idx'])} members, {len(data['nonmember_idx'])} non-members, "
             f"{len(data['test_loader'].dataset)} test")

    device = get_device()
    model = get_model(config["model"]["name"]).to(device)
    history = train(model, data["train_loader"], data["test_loader"], config, device, log)

    save_json({"final_test_acc": history[-1]["test_acc"], "history": history}, run_dir / "results.json")
    ckpt_dir = Path(config["output"]["checkpoints_dir"]) / run_dir.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / "model.pt")
    log.info(f"final test acc  {history[-1]['test_acc']:.4f}")
    log.info(f"model saved     {ckpt_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
