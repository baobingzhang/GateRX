"""Train GateRX on a small UEA dataset and classify inputs with a missing sensor group (~1 min, CPU)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gaterx import GateRX, auto_group  # noqa: E402
from gaterx.data import load_uea  # noqa: E402

x_tr, y_tr, x_te, y_te = load_uea("BasicMotions")  # (N, C, T) arrays, integer labels
groups = auto_group(x_tr)  # or your sensor layout, e.g. [[0, 1, 2], [3, 4, 5]]
model = GateRX(groups, seed=0).fit(x_tr, y_tr)

print("clean accuracy:", (model.predict(x_te) == y_te).mean())

# the first group fails on every test input: pass the channel-availability mask
avail = np.ones(x_te.shape[:2], bool)
avail[:, groups[0]] = False
print(f"without group {groups[0]}:", (model.predict(x_te, avail) == y_te).mean())
