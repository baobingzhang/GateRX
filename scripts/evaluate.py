"""Clean accuracy and the six structured-failure protocols for one dataset and seed.

    python scripts/evaluate.py --dataset BasicMotions --seed 0      # any UEA dataset (auto-download)
    python scripts/evaluate.py --dataset uci_har --seed 0           # UCI-HAR (auto-download)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gaterx import GateRX  # noqa: E402
from gaterx.corruptions import PROTOCOLS, corrupt, drop_groups, worst_case_subsets  # noqa: E402
from gaterx.data import load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-trials", type=int, default=3)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    x_tr, y_tr, x_te, y_te, groups, config = load(a.dataset)
    print(f"{a.dataset}: train {x_tr.shape}, test {x_te.shape}, groups {groups}")
    t0 = time.time()
    model = GateRX(groups, seed=a.seed, **config).fit(x_tr, y_tr)
    print(f"trained in {time.time() - t0:.0f}s")

    acc = lambda xc, av: float((model.predict(xc, av) == y_te).mean())
    mu = x_tr.mean(axis=(0, 2), keepdims=True)
    sd = x_tr.std(axis=(0, 2), keepdims=True) + 1e-8
    res = {"clean": acc(x_te, None)}
    rng = np.random.default_rng(a.seed * 7919 + 13)
    G = len(groups)
    for proto, sev in PROTOCOLS.items():
        if proto == "worst_case":  # minimum over every dropped subset of k groups
            for k in range(1, G):
                res[f"{proto}@{k}"] = min(acc(*drop_groups(x_te, groups, d, mu)) for d in worst_case_subsets(G, k))
            continue
        for s in sev:
            res[f"{proto}@{s}"] = float(np.mean([acc(*corrupt(proto, s, x_te, groups, mu, sd, rng))
                                                 for _ in range(a.n_trials)]))
    rob = [v for k, v in res.items() if k != "clean"]
    res["robust_mean"] = float(np.mean(rob))

    print(f"\n{'protocol':<22}{'accuracy':>9}")
    for k, v in res.items():
        print(f"{k:<22}{100 * v:>8.1f}%")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.dataset}_seed{a.seed}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
