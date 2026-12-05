"""Dataset helpers. UEA archives download automatically through aeon; UCI-HAR is fetched once from
the UCI repository. PAMAP2, Opportunity and Chapman follow the splits described in the paper and are
not redistributed here; pass your own arrays to GateRX together with the groups below."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

# sensor groups used in the paper (channel indices of the preprocessed arrays)
GROUPS = {
    "uci_har": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],  # body acc. | gyroscope | total acc.
    "pamap2": [list(range(0, 9)), list(range(9, 18)), list(range(18, 27)), [27]],  # hand | chest | ankle | heart rate
    "opportunity": [[0, 1, 2, 19, 20, 21], [3, 4, 5, 16, 17, 18],  # legs | torso
                    [6, 7, 8, 13, 14, 15, 28, 29, 30, 31, 32, 33],  # left arm
                    [9, 10, 11, 22, 23, 24, 25, 26, 27, 34, 35, 12]],  # right arm
    "chapman": [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]],  # I-III | aVR-aVF | V1-V3 | V4-V6
}
# settings of the paper: HAR uses a time-blocked validation split and a smaller joint expert
HAR_CONFIG = dict(val_split="block", joint_n_kernels=2000)
DEFAULT_CONFIG = dict(val_split="random", joint_n_kernels=6250)

UCI_HAR_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
_HAR_SIGNALS = ["body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z",
                "total_acc_x", "total_acc_y", "total_acc_z"]


def _encode(y_tr, y_te):
    classes = np.unique(np.concatenate([y_tr, y_te]))
    return np.searchsorted(classes, y_tr), np.searchsorted(classes, y_te)


def _pad(xs):
    """Equal length: zero-pad every series (and both splits) to the longest one."""
    T = max(s.shape[-1] for x in xs for s in x)
    return [np.stack([np.pad(s, ((0, 0), (0, T - s.shape[-1]))) for s in x]).astype(np.float32) for x in xs]


def load_uea(name, extract_path="data/uea"):
    from aeon.datasets import load_classification

    x_tr, y_tr = load_classification(name, split="train", extract_path=extract_path)
    x_te, y_te = load_classification(name, split="test", extract_path=extract_path)
    x_tr, x_te = _pad([list(x_tr), list(x_te)])
    x_tr, x_te = np.nan_to_num(x_tr), np.nan_to_num(x_te)
    y_tr, y_te = _encode(y_tr, y_te)
    return x_tr, y_tr, x_te, y_te


def load_uci_har(root="data/uci_har"):
    root = Path(root)
    cache = root / "uci_har.npz"
    if not cache.exists():
        root.mkdir(parents=True, exist_ok=True)
        print("[data] downloading UCI-HAR (~60 MB) ...")
        outer = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(UCI_HAR_URL).read()))
        inner = zipfile.ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip")))
        arr = {}
        for split in ("train", "test"):
            sig = [np.loadtxt(inner.open(f"UCI HAR Dataset/{split}/Inertial Signals/{s}_{split}.txt"))
                   for s in _HAR_SIGNALS]
            arr[f"x_{split}"] = np.stack(sig, 1).astype(np.float32)
            arr[f"y_{split}"] = np.loadtxt(inner.open(f"UCI HAR Dataset/{split}/y_{split}.txt")).astype(np.int64) - 1
        np.savez_compressed(cache, **arr)
    d = np.load(cache)
    return d["x_train"], d["y_train"], d["x_test"], d["y_test"]


def load(name):
    """Return (x_train, y_train, x_test, y_test, groups, config) with the paper's GateRX settings."""
    if name == "uci_har":
        return (*load_uci_har(), GROUPS["uci_har"], HAR_CONFIG)
    x_tr, y_tr, x_te, y_te = load_uea(name)
    from .grouping import auto_group

    return x_tr, y_tr, x_te, y_te, auto_group(x_tr), DEFAULT_CONFIG
