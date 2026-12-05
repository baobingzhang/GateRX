"""GateRX: mask-routed subset ridge experts + a quality-gated joint-channel expert (Algorithm 1)."""

from __future__ import annotations

import numpy as np

from .corruptions import build_aug, group_mask
from .features import GroupFeat
from .ridge import SubsetRidge, trained_subsets

GATE_GRID = [None] + [(t, b) for t in (1.0, 3.0, 10.0, 30.0, 100.0) for b in (-2.0, -1.0, -0.5, 0.0, 0.5)]


def _onehot(y, K):
    Y = -np.ones((len(y), K), np.float32)
    Y[np.arange(len(y)), y] = 1
    return Y


class GateRX:
    """Closed-form classifier for multivariate time series with failing sensors.

    Parameters
    ----------
    groups : list of lists of channel indices (the sensor groups, G = len(groups)).
    n_kernels : MiniRocket kernel budget, split over the groups.
    joint_n_kernels : MultiRocket kernels of the joint-channel expert (plus Hydra); the paper uses
        6250 (UEA, ECG) and 2000 (HAR).
    aug_copies, val_aug : structured-corruption copies of the training / validation rows (R).
    val_split : "random" or "block" (last contiguous 20% of the training set; use for HAR, where
        windows are stored subject by subject).
    fail_closed : shut the gate outside the 99th-percentile envelope of clean validation statistics.
    """

    def __init__(self, groups, n_kernels=10000, joint_n_kernels=6250, aug_copies=5, val_aug=5,
                 val_split="random", fail_closed=True, seed=0, verbose=True):
        self.groups = [list(map(int, g)) for g in groups]
        self.n_kernels, self.joint_n_kernels = n_kernels, joint_n_kernels
        self.aug_copies, self.val_aug = aug_copies, val_aug
        self.val_split, self.fail_closed, self.seed = val_split, fail_closed, seed
        self.log = print if verbose else (lambda *a, **k: None)

    # ------------------------------------------------------------------ quality statistics z(x)
    def _q(self, x):
        d = np.diff(x, axis=2)
        v = x.var(2) + 1e-8
        dv = d.var(2) + 1e-8
        imputed = (np.abs(x - self.mu) < 1e-7).mean(2)
        flat = (np.abs(d) < 1e-7).mean(2)
        f = [np.log(v), np.log(dv), np.log(dv / v), imputed, flat]
        if self.fail_closed:  # level offset and linear trend in standardised units
            z = (x - self.mu) / self.sd
            r = np.linspace(-1.0, 1.0, x.shape[2], dtype=np.float32)
            f += [z.mean(2), (z * r).mean(2) / (r * r).mean()]
        return np.concatenate(f, 1).astype(np.float32)

    def _qf(self, x):
        return (self._q(x) - self.qm) / self.qs

    # ------------------------------------------------------------------ training
    def fit(self, x, y):
        """x: (N, C, T) float array of clean training series; y: (N,) integer labels 0..K-1."""
        x = np.asarray(x, np.float32)
        y = np.asarray(y, np.int64)
        np.random.seed(self.seed)
        G, s = len(self.groups), self.seed
        self.K = K = int(y.max()) + 1
        nv = int(0.2 * len(x))
        if self.val_split == "block":
            va, tr = np.arange(len(x) - nv, len(x)), np.arange(len(x) - nv)
        else:
            idx = np.random.default_rng(42).permutation(len(x))
            va, tr = idx[:nv], idx[nv:]
        self.mu = x.mean(axis=(0, 2), keepdims=True)
        self.sd = x.std(axis=(0, 2), keepdims=True) + 1e-8
        cat = lambda Fs: np.concatenate(Fs, 1)
        aug_tr = build_aug(x[tr], self.groups, self.mu, self.sd, self.aug_copies, s)
        aug_va = build_aug(x[va], self.groups, self.mu, self.sd, self.val_aug, s + 77)

        # (i)-(iii) group-wise features, corruption-augmented rows, one ridge expert per subset
        self.log(f"[GateRX] N={len(tr)} train / {len(va)} val, G={G}, K={K}: encoding ...")
        self.gf = GroupFeat(self.groups, "minirocket", self.n_kernels, s)
        Fall = self.gf.fit(x)
        X = np.concatenate([cat([f[tr] for f in Fall])] + [cat(self.gf.transform(xc)) for xc, _ in aug_tr])
        Y1h = _onehot(np.tile(y[tr], 1 + len(aug_tr)), K)
        Xv = [(cat([f[va] for f in Fall]), None)]
        Xv += [(cat(self.gf.transform(xc)), group_mask(av, self.groups)) for xc, av in aug_va]
        subsets = trained_subsets(G)
        self.log(f"[GateRX] solving {len(subsets)} subset experts from one Gram matrix {X.shape[1]}^2 ...")
        self.rx = SubsetRidge([f.shape[1] for f in Fall], K).fit(X, Y1h, Xv, y[va], subsets)
        del X

        # (iv) joint-channel expert f_J (MultiRocket+Hydra on all channels, clean rows only)
        self.log("[GateRX] joint-channel expert ...")
        self.gj = GroupFeat([list(range(x.shape[1]))], "multirocket+hydra", self.joint_n_kernels, s + 1000)
        Fj = self.gj.fit(x)[0]
        self.fj = SubsetRidge([Fj.shape[1]], K).fit(Fj[tr], _onehot(y[tr], K), [(Fj[va], None)], y[va], [(0,)])
        Xv_j = [Fj[va]] + [self.gj.transform(xc)[0] for xc, _ in aug_va]

        # quality gate: ridge on z(x), clean training rows vs. their corrupted copies
        Q0 = self._q(x[tr])
        self.qm, self.qs = Q0.mean(0), Q0.std(0) + 1e-6
        QX = np.concatenate([self._qf(x[tr])] + [self._qf(xc) for xc, _ in aug_tr])
        Qv = [self._qf(x[va])] + [self._qf(xc) for xc, _ in aug_va]
        Yg = -np.ones((len(QX), 2), np.float32)
        Yg[: len(tr), 1] = 1
        Yg[len(tr) :, 0] = 1
        yvg = np.concatenate([np.ones(len(Qv[0]), int)] + [np.zeros(len(q), int) for q in Qv[1:]])
        self.gate = SubsetRidge([QX.shape[1]], 2).fit(QX, Yg, [(np.concatenate(Qv), None)], yvg, [(0,)])
        # fail-closed envelope tau: 99th percentile of ||z||_inf on clean validation rows
        self.tau = float(np.quantile(np.abs(Qv[0]).max(1), 0.99)) if self.fail_closed else np.inf

        # choose (t, b) or "gate off" on validation: mean of clean and corrupted accuracy
        yv = y[va]
        score = {}
        for tb in GATE_GRID:
            self.tb = tb
            cl = (self._logits(Xv[0][0], Xv_j[0], None, Qv[0]).argmax(1) == yv).mean()
            cr = [(self._logits(Xf, Xv_j[i], gm, Qv[i]).argmax(1) == yv).mean() for i, (Xf, gm) in enumerate(Xv[1:], 1)]
            score[tb] = 0.5 * cl + 0.5 * float(np.mean(cr))
        # ties are broken toward the more open gate (lower bias, softer temperature)
        self.tb = max(score, key=lambda k: (round(score[k], 6), k is not None, -(k[1] if k else 0), -(k[0] if k else 0)))
        self.log(f"[GateRX] gate (t, b) = {self.tb}, validation score {score[self.tb]:.4f}")
        return self

    # ------------------------------------------------------------------ inference
    def gate_open(self, Q, gm=None):
        """p = sigma(t (s_g - b)); 0 if a group is missing or z leaves the clean envelope."""
        if self.tb is None:
            return np.zeros(len(Q))
        t, b = self.tb
        lo = self.gate.logits(Q)
        p = 1.0 / (1.0 + np.exp(-np.clip(t * (lo[:, 1] - lo[:, 0] - b), -50, 50)))
        if gm is not None:
            p = p * gm.all(1)
        return p * (np.abs(Q).max(1) <= self.tau)

    def _logits(self, Xf, Xj, gm, Q):
        base = self.rx.logits(Xf, gm)
        if self.tb is None:
            return base
        p = self.gate_open(Q, gm)[:, None]
        return (1 - p) * base + p * self.fj.logits(Xj)

    def decision_function(self, x, avail=None):
        """x: (N, C, T); avail: (N, C) bool channel-availability mask, or None if nothing is flagged.

        Unavailable channels should hold any placeholder value (the training mean is used in the
        paper); they never reach the selected expert.
        """
        x = np.asarray(x, np.float32)
        if avail is not None:
            x = np.where(avail[:, :, None], x, self.mu)
        Xf = np.concatenate(self.gf.transform(x), 1)
        return self._logits(Xf, self.gj.transform(x)[0], group_mask(avail, self.groups), self._qf(x))

    def predict(self, x, avail=None):
        return self.decision_function(x, avail).argmax(1)
