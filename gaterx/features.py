"""Group-wise random-kernel encoders (MiniRocket per group; MultiRocket+Hydra for the joint expert)."""

from __future__ import annotations

import os

import numpy as np

N_JOBS = int(os.environ.get("GATERX_N_JOBS", "8"))


def make_kernel(kind, n_kernels, seed):
    from aeon.transformations.collection.convolution_based import MiniRocket, MultiRocket

    if kind == "minirocket":
        return MiniRocket(n_kernels=n_kernels, random_state=seed)
    if kind == "multirocket":
        return MultiRocket(n_kernels=n_kernels, random_state=seed, n_jobs=N_JOBS)
    if kind == "hydra":
        from aeon.transformations.collection.convolution_based import HydraTransformer

        return HydraTransformer(random_state=seed, n_jobs=N_JOBS, output_type="numpy")
    raise ValueError(kind)


class GroupFeat:
    """phi_g: one fixed random-kernel transform per channel group, then per-feature standardisation.

    ``kind`` is "minirocket" or a "+"-joined list (e.g. "multirocket+hydra"). The kernel budget
    ``n_kernels_total`` is split evenly over the groups.
    """

    def __init__(self, groups, kind, n_kernels_total, seed):
        self.groups = groups
        self.kinds = kind.split("+")
        nk = max(84 * 4, n_kernels_total // len(groups))
        self.tf = {k: [make_kernel(k, nk, seed + g) for g in range(len(groups))] for k in self.kinds}
        self.mu = self.sd = None

    def _raw(self, x, fit=False):
        tmin = 10 if "multirocket" in self.kinds else 9  # minimum series length of the kernels
        if x.shape[-1] < tmin:
            x = np.pad(x, ((0, 0), (0, 0), (0, tmin - x.shape[-1])), mode="edge")
        out = []
        for g, ch in enumerate(self.groups):
            parts = []
            for k in self.kinds:
                t = self.tf[k][g]
                f = np.asarray(t.fit_transform(x[:, ch, :]) if fit else t.transform(x[:, ch, :]), dtype=np.float32)
                parts.append(np.sqrt(np.clip(f, 0, None)) if k == "hydra" else f)
            out.append(np.concatenate(parts, 1).astype(np.float32))
        return out

    def fit(self, x):
        raw = self._raw(x, fit=True)
        self.mu = [f.mean(0) for f in raw]
        self.sd = [f.std(0) + 1e-6 for f in raw]
        return [(f - m) / s for f, m, s in zip(raw, self.mu, self.sd)]

    def transform(self, x):
        return [(f - m) / s for f, m, s in zip(self._raw(x), self.mu, self.sd)]
