"""Shared helpers: configs, seeds, device, run folders and logging."""

import json
import logging
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path):
    """Read a YAML config file into a dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_overrides(config, epsilon=None):
    """Apply --epsilon and build the run name. Used by main.py and shadows.py, so a target run
    and its shadow models always get the same name (that is how attack.py matches them)."""
    dp = config["dp"]
    if "personalized" in dp:
        if epsilon is not None:
            raise ValueError("--epsilon does not apply to personalized DP: set the groups in the config")
        epsilons = "-".join(f"{g['epsilon']:g}" for g in dp["personalized"]["groups"])
        config["name"] = f"{config['name']}_eps{epsilons}"
        return config
    if epsilon is not None:
        dp["epsilon"] = epsilon
    if dp["enabled"]:
        config["name"] = f"{config['name']}_eps{dp['epsilon']:g}"
    return config


def set_seed(seed):
    """Fix all random seeds so runs can be repeated exactly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Slower, but makes GPU results repeatable
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """Use the GPU if there is one, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_run_dir(config):
    """Create results/<name>_<timestamp>/ and save the config actually used in it
    (including any command-line overrides, e.g. --epsilon)."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(config["output"]["results_dir"]) / f"{config['name']}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    return run_dir


def get_logger(run_dir):
    """Log to the console and to <run_dir>/log.txt."""
    logger = logging.getLogger(str(run_dir))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S")
    for handler in (logging.StreamHandler(), logging.FileHandler(Path(run_dir) / "log.txt", encoding="utf-8")):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def save_json(obj, path):
    """Save a dictionary of results as readable JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)