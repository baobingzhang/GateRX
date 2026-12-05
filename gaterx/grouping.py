"""Channel groups when no sensor layout is given: spectral clustering of pairwise normalised mutual
information, number of groups by the eigengap (at most 8), on at most 500 training series."""

from __future__ import annotations

import numpy as np


def _discretize(x, n_bins=32):
    edges = np.linspace(x.min(), x.max() + 1e-8, n_bins + 1)
    return np.digitize(x, edges) - 1


def _nmi_matrix(x, n_samples=256, n_bins=32):
    from sklearn.metrics import normalized_mutual_info_score

    N, C, _ = x.shape
    idx = np.random.default_rng(42).choice(N, min(n_samples, N), replace=False)
    feat = [np.array([_discretize(s, n_bins) for s in x[idx, c, :]]).ravel() for c in range(C)]
    W = np.eye(C, dtype=np.float32)
    for i in range(C):
        for j in range(i + 1, C):
            W[i, j] = W[j, i] = normalized_mutual_info_score(feat[i], feat[j])
    return W


def _eigengap_k(W, kmax=8):
    from scipy.linalg import eigh

    d = 1.0 / np.sqrt(W.sum(axis=1) + 1e-8)
    L = np.eye(len(W)) - d[:, None] * W * d[None, :]
    ev = np.sort(eigh(L, eigvals_only=True))[: kmax + 1]
    return min(max(2, int(np.argmax(np.diff(ev))) + 1), kmax)


def auto_group(x, kmax=8, num_groups=None):
    """x: (N, C, T) training series. Returns a list of channel-index lists."""
    from sklearn.cluster import SpectralClustering

    x = np.asarray(x)[:500]
    C = x.shape[1]
    if C == 1:
        return [[0]]
    kmax = min(kmax, C)
    W = _nmi_matrix(x)
    k = num_groups or _eigengap_k(W, kmax)
    labels = SpectralClustering(n_clusters=k, affinity="precomputed", random_state=42,
                                assign_labels="kmeans").fit_predict(W)
    groups = [sorted(int(c) for c in np.where(labels == g)[0]) for g in range(k)]
    return [g for g in groups if g]
