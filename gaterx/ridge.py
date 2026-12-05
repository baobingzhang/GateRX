"""Bank of closed-form ridge experts, one per subset of sensor groups, from one shared Gram matrix."""

from __future__ import annotations

import itertools

import numpy as np

ALPHAS = np.logspace(-1, 4, 6)


def trained_subsets(G):
    """All 2^G - 1 subsets for G <= 5; otherwise subsets of size 1, 2, G-2, G-1, G."""
    sizes = range(1, G + 1) if G <= 5 else sorted({1, 2, G - 2, G - 1, G})
    return [s for k in sizes for s in itertools.combinations(range(G), k)]


class SubsetRidge:
    """W_S = (F_S^T F_S + lambda_S I)^{-1} F_S^T Y for every subset S of feature blocks.

    ``dims`` are the feature widths of the blocks (groups). lambda_S is chosen per expert on a
    validation list [(X_val, group_mask_val or None), ...] by mean accuracy.
    """

    def __init__(self, dims, K):
        self.off = np.concatenate([[0], np.cumsum(dims)]).astype(int)
        self.K = K
        self.W = {}  # subset -> (W, b, alpha)

    def cols(self, S):
        return np.concatenate([np.arange(self.off[g], self.off[g + 1]) for g in S])

    def fit(self, X, Y1h, val, yv, S_list):
        xm = X.mean(0)
        Xc = (X - xm).astype(np.float32)
        self.xm = xm
        if len(S_list) == 1 and len(S_list[0]) == len(self.off) - 1 and X.shape[1] > len(X):
            return self._fit_dual(Xc, xm, Y1h, val, yv, S_list[0])
        A = (Xc.T @ Xc).astype(np.float64)  # shared Gram matrix
        XtY = (Xc.T @ (Y1h - Y1h.mean(0))).astype(np.float64)
        ym = Y1h.mean(0)
        for S in S_list:
            c = self.cols(S)
            ev, V = np.linalg.eigh(A[np.ix_(c, c)])  # one eigendecomposition gives every lambda
            VB = V.T @ XtY[c]
            best = (-1, None)
            for al in ALPHAS:
                W = V @ (VB / (ev + al * len(X) / 1000.0)[:, None])
                b = ym - xm[c] @ W
                accs = []
                for Xv, gv in val:  # only validation rows on which S is available
                    ok = gv[:, list(S)].all(1) if gv is not None else np.ones(len(Xv), bool)
                    if ok.any():
                        accs.append(((Xv[ok][:, c] @ W + b).argmax(1) == yv[ok]).mean())
                sc = float(np.mean(accs)) if accs else 0.0
                if sc > best[0]:
                    best = (sc, (W.astype(np.float32), b.astype(np.float32), al))
            self.W[S] = best[1]
        return self

    def _fit_dual(self, Xc, xm, Y1h, val, yv, S):
        """Full-set ridge in dual form when F > M: W = X^T (X X^T + lambda I)^{-1} Y."""
        ym = Y1h.mean(0)
        ev, U = np.linalg.eigh((Xc @ Xc.T).astype(np.float64))
        UY = U.T @ (Y1h - ym).astype(np.float64)
        best = (-1, None)
        for al in ALPHAS:
            A = U @ (UY / (ev + al * len(Xc) / 1000.0)[:, None])
            W = (Xc.T @ A.astype(np.float32)).astype(np.float64)
            b = ym - xm @ W
            sc = float(np.mean([((Xv @ W + b).argmax(1) == yv).mean() for Xv, _ in val]))
            if sc > best[0]:
                best = (sc, (W.astype(np.float32), b.astype(np.float32), al))
        self.W[S] = best[1]
        return self

    def logits(self, X, gmask=None):
        """Route each row to the expert of exactly its available groups (gmask (N, G) bool).

        gmask None = all groups available. An untrained subset is routed to the average of the
        largest trained subsets it contains.
        """
        N, G = len(X), len(self.off) - 1
        if gmask is None:
            gmask = np.ones((N, G), bool)
        out = np.zeros((N, self.K), np.float32)
        pats, inv = np.unique(gmask, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        for pi, p in enumerate(pats):
            rows = np.where(inv == pi)[0]
            S = tuple(int(g) for g in np.where(p)[0]) or tuple(range(G))
            if S in self.W:
                experts = [S]
            else:
                cand = [T for T in self.W if set(T) <= set(S)]
                mx = max(len(T) for T in cand)
                experts = [T for T in cand if len(T) == mx]
            acc = 0
            for T in experts:
                W, b, _ = self.W[T]
                acc = acc + X[rows][:, self.cols(T)] @ W + b
            out[rows] = acc / len(experts)
        return out
