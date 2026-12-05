<div align="center">

# GateRX

**Mask-Routed Subset Experts with a Quality Gate for Multivariate Time-Series Classification under Missing and Corrupted Sensors**

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#installation)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CPU only](https://img.shields.io/badge/hardware-CPU%20only-lightgrey.svg)](#)

</div>

Sensors fail at deployment: a wearable unit runs out of battery, an ECG electrode detaches, a radio
link drops segments. GateRX is a closed-form classifier built for this setting. It trains in minutes on
a CPU and needs no GPU.

<p align="center"><img src="assets/overview.png" width="92%" alt="GateRX overview"></p>

- **Group-wise encoders.** Each sensor group has its own fixed random-kernel encoder (MiniRocket), so losing
  one group leaves the features of the others unchanged.
- **Mask-routed subset experts.** One ridge expert per subset of groups, all solved from a single Gram
  matrix. The availability mask sends each input to the expert of exactly its available groups.
- **Quality gate.** When every group is present, a gate on signal-quality statistics decides how much to
  trust a joint-channel MultiRocket+Hydra expert. It fails closed on inputs outside the clean range.

## Installation

```bash
git clone https://github.com/baobingzhang/GateRX.git
cd GateRX
pip install -r requirements.txt
```

## Quick start

```python
import numpy as np
from gaterx import GateRX, auto_group
from gaterx.data import load_uea

x_tr, y_tr, x_te, y_te = load_uea("BasicMotions")      # (N, C, T) arrays, integer labels
groups = auto_group(x_tr)                               # or your sensor layout, e.g. [[0, 1, 2], [3, 4, 5]]
model = GateRX(groups).fit(x_tr, y_tr)

model.predict(x_te)                                     # all sensors healthy

avail = np.ones(x_te.shape[:2], dtype=bool)             # channel-availability mask (N, C)
avail[:, groups[0]] = False                             # the first sensor group is offline
model.predict(x_te, avail)
```

Run it end to end with `python examples/quickstart.py` (about one minute).

## Robustness evaluation

`scripts/evaluate.py` trains GateRX and reports clean accuracy and the six failure protocols of the
paper (three severities each, worst-case masking over every subset of dropped groups):

```bash
python scripts/evaluate.py --dataset uci_har --seed 0        # UCI-HAR, downloaded on first use
python scripts/evaluate.py --dataset Epilepsy --seed 0       # any UEA dataset, via aeon
```

| Protocol | Severity | Mask given to the model |
|---|---|:---:|
| group drop | probability that a sensor group fails | ✓ |
| channel drop | probability that a channel fails | ✓ |
| block failure | fraction of adjacent channels that fail | ✓ |
| additive noise | fraction of channels at 0 dB SNR | ✗ |
| segment loss | fraction of every series lost | ✗ |
| worst-case masking | number of masked groups (minimum over subsets) | ✓ |

Results are written to `results/<dataset>_seed<seed>.json`.

## Your own data

GateRX needs the series as a float array `(N, C, T)`, integer labels `0..K-1` and the sensor groups as
lists of channel indices. At test time, pass `avail` (N, C) for failures you can detect (a disconnected
sensor) and nothing for those you cannot (noise, dropouts); the gate handles the latter.

| Argument | Default | Meaning |
|---|---|---|
| `n_kernels` | 10000 | MiniRocket kernels, split over the groups |
| `joint_n_kernels` | 6250 | MultiRocket kernels of the joint expert (2000 for HAR in the paper) |
| `aug_copies` | 5 | structured-corruption copies of the training set |
| `val_split` | `"random"` | `"block"` holds out the last 20% (use when windows are stored subject by subject) |
| `fail_closed` | `True` | shut the gate outside the clean-validation envelope |

## Repository layout

```
gaterx/
  model.py        GateRX: training (Algorithm 1) and inference
  ridge.py        subset ridge experts from one Gram matrix
  features.py     group-wise random-kernel encoders
  corruptions.py  failure protocols and training augmentation
  grouping.py     automatic channel grouping (NMI + spectral clustering)
  data.py         UEA / UCI-HAR loaders and the sensor groups used in the paper
scripts/evaluate.py
examples/quickstart.py
```

## Citation

```bibtex
@article{gaterx,
  title   = {GateRX: Mask-Routed Subset Experts with a Quality Gate for Multivariate
             Time-Series Classification under Missing and Corrupted Sensors},
  note    = {Under review},
  year    = {2026}
}
```

## License

MIT. See [LICENSE](LICENSE).
