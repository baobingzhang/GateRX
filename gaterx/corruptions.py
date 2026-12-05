"""Structured sensor-failure protocols (Sec. V of the paper).

Every protocol takes a raw batch ``x`` of shape (N, C, T) and returns the corrupted batch and,
for detectable failures, the channel-availability mask ``avail`` (N, C). Missing values are
replaced by the training mean of the channel (``mu``), identically for every method.

    group_drop    s = p     each sensor group dropped i.i.d. w.p. p (>= 1 group kept)   mask known
    channel_drop  s = p     each channel dropped i.i.d. w.p. p (>= 1 channel kept)      mask known
    block_fail    s = frac  one contiguous block of round(frac*C) channels fails        mask known
    noise         s = frac  round(frac*C) channels get Gaussian noise at 0 dB SNR      blind
    segment_loss  s = frac  every channel loses a contiguous span of frac*T             blind
    worst_case    s = k     worst accuracy over dropped subsets of k groups             mask known
"""

from __future__ import annotations

import itertools

import numpy as np

PROTOCOLS = {
    "group_drop": [0.25, 0.5, 0.75],
    "channel_drop": [0.25, 0.5, 0.75],
    "block_fail": [0.25, 0.5, 0.75],
    "noise": [0.25, 0.5, 0.75],
    "segment_loss": [0.25, 0.5, 0.75],
    "worst_case": None,  # k = 1 .. G-1
}
AUG_PROTOS = ["channel_drop", "block_fail", "segment_loss", "noise", "group_drop"]


def corrupt(proto, s, x, groups, mu, sd, rng):
    """Return (x_corrupted, avail) with avail (N, C) bool, or None for blind corruptions."""
    N, C, T = x.shape
    x = x.copy()
    avail = np.ones((N, C), dtype=bool)
    if proto == "group_drop":
        G = len(groups)
        keep = rng.random((N, G)) >= s
        empty = ~keep.any(1)
        keep[np.where(empty)[0], rng.integers(0, G, empty.sum())] = True
        for g, ch in enumerate(groups):
            avail[:, ch] = keep[:, [g]]
    elif proto == "channel_drop":
        avail = rng.random((N, C)) >= s
        empty = ~avail.any(1)
        avail[np.where(empty)[0], rng.integers(0, C, empty.sum())] = True
    elif proto == "block_fail":
        k = max(1, min(C - 1, int(round(s * C))))
        starts = rng.integers(0, C - k + 1, N)
        for i, st in enumerate(starts):
            avail[i, st : st + k] = False
    elif proto == "noise":
        k = max(1, int(round(s * C)))
        for i in range(N):
            ch = rng.choice(C, k, replace=False)
            x[i, ch] += rng.standard_normal((k, T)) * sd[0, ch]  # 0 dB: noise power = signal power
        return x, None
    elif proto == "segment_loss":
        L = max(1, int(round(s * T)))
        st = rng.integers(0, T - L + 1, (N, C))
        for i in range(N):
            for c in range(C):
                x[i, c, st[i, c] : st[i, c] + L] = mu[0, c, 0]
        return x, None
    else:
        raise ValueError(proto)
    return np.where(avail[:, :, None], x, mu), avail


def drop_groups(x, groups, drop, mu):
    """Deterministically remove the groups in ``drop`` (worst-case protocol)."""
    avail = np.ones(x.shape[:2], bool)
    for g in drop:
        avail[:, groups[g]] = False
    return np.where(avail[:, :, None], x, mu), avail


def worst_case_subsets(G, k, cap=30):
    """Dropped subsets of size k: all of them for G <= 5, else at most ``cap`` with a fixed seed."""
    allc = list(itertools.combinations(range(G), k))
    if G <= 5 or len(allc) <= cap:
        return allc
    pick = np.random.default_rng(1000 + 31 * G + k).choice(len(allc), cap, replace=False)
    return [allc[i] for i in sorted(pick)]


def build_aug(x, groups, mu, sd, copies, seed, smax=0.6):
    """R structured-corruption copies of the training inputs, severity ~ U(0.1, smax)."""
    rng = np.random.default_rng(seed + 991)
    out = []
    for c in range(copies):
        proto = AUG_PROTOS[c % len(AUG_PROTOS)]
        out.append(corrupt(proto, float(rng.uniform(0.1, smax)), x, groups, mu, sd, rng))
    return out


def group_mask(avail, groups):
    """Channel mask (N, C) -> group mask (N, G); a group counts as available if any channel is."""
    if avail is None:
        return None
    return np.stack([avail[:, ch].any(1) for ch in groups], 1)
