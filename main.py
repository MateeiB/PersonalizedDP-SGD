"""Step 0: check that the environment works.

Run from the project folder:
    python main.py --config configs/mnist.yaml

It prints the library versions and the GPU, loads the config, sets the seed,
and creates a run folder under results/. Later steps will add training here.
"""

import argparse
import platform

import torch

from src.utils import get_device, get_logger, load_config, make_run_dir, save_json, set_seed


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


if __name__ == "__main__":
    main()
