"""Paths, labels, the seed and the provenance record shared by embed.py and probe.py."""
import json
import os
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

import torch

DATA = Path("data")
RESULTS = Path("results")
EMBEDDINGS = Path("embeddings")
# Seed of the cross-validation folds.
SEED = 2026
CLASSES = ("cat", "dog")  # label 0 and label 1; the competition asks for the probability of a dog


def label_of(name):
    """The label of a labelled image from its file name: train/cat.123.jpg is 0, train/dog.123.jpg is 1."""
    kind = Path(name).name.split(".")[0]
    if kind not in CLASSES:
        raise ValueError(f"{name}: a labelled file name starts with cat. or dog.")
    return CLASSES.index(kind)


def test_id_of(name):
    """The id the submission gives an image of the test set: test/123.jpg is 123."""
    return int(Path(name).stem)


def labelled_names(data=DATA):
    """The labelled images as paths relative to `data`, sorted: train/cat.0.jpg, train/cat.1.jpg, ..."""
    return sorted(f"train/{path.name}" for path in (data / "train").glob("*.jpg"))


def test_names(data=DATA):
    """The test images as paths relative to `data`, in the order of their ids."""
    return sorted((f"test/{path.name}" for path in (data / "test").glob("*.jpg")), key=test_id_of)


def default_device():
    """'cuda' when torch sees a GPU (ROCm builds report it as cuda), else 'cpu'."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def hardware():
    info = {"cpu": platform.processor() or platform.machine(), "threads": os.cpu_count()}
    try:
        info["cpu"] = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_runtime"] = f"ROCm {torch.version.hip}" if torch.version.hip else f"CUDA {torch.version.cuda}"
    return info


def versions(packages=("numpy", "torch", "torchvision", "open-clip-torch", "timm", "transformers", "scikit-learn", "pillow")):
    found = {"python": sys.version.split()[0]}
    for package in packages:
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return found


def provenance(**extra):
    """Command line, date, hardware and package versions, plus `extra`."""
    return {"command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]), "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "hardware": hardware(),
            "versions": versions(), **extra}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")
