#!/usr/bin/env python3
"""Measure predictability from keyed C1 samples and replay R47 at fixed anchors.

Run with the local docs/c1_48 data directory. Only NumPy is required.
"""

import argparse
from pathlib import Path

import numpy as np

# R47 coefficients in patches/engine-mul1/0017-ergo-c1-reach.patch.
WEIGHTS = np.array(
    [
        [
            -1.42632,
            0.70212,
            0.34127,
            -0.14811,
            0.44219,
            0.88402,
            0.16030,
            -0.18746,
            0.00317,
            -0.00837,
        ],
        [0.25221, 1.09171, 0.23862, -0.00485, 0, 0, 0.06315, -0.03268, -0.30098, 0],
        [
            -0.78404,
            0.63631,
            0.33732,
            -0.17161,
            -0.34687,
            0.35309,
            0.00440,
            0.89684,
            0.16037,
            0.03699,
        ],
        [
            -0.03001,
            0.83757,
            0.23858,
            0.09255,
            0.03902,
            -0.16759,
            0.05881,
            -0.19458,
            0.26038,
            0,
        ],
    ]
)
# Measured medians in the diagnostic stream at 1.8 GHz, pooled last two
# bins for monotonicity. Only used for relative replay estimates.
COST = np.array([50.53, 59.68, 66.54, 72.86, 79.51, 87.17, 94.99, 100.47, 100.47])


def predictability(draws):
    # One selected ID at each absolute position up to the first W1 fault.
    # For iid Gumbels G, the winner I is independent of max(log(p)+G).
    # E[G_I - gamma] = H(p) and E[exp(-G_I)] = sum(p_i**2).
    doc, _, root, matched = draws[:, :4].astype(int).T
    noise = draws[:, 4:]  # offsets -2 through +3 relative to cache position
    print(
        "Mean G minus gamma at offsets -2 through +3",
        np.round(noise.mean(0) - np.euler_gamma, 4),
    )
    g = noise[:, 3]
    for label, keep in [
        ("all", root >= 0),
        ("root", root == 1),
        ("root hit", matched == 1),
        ("root miss", matched == 0),
    ]:
        values = np.column_stack((g - np.euler_gamma, np.exp(-g), np.ones(len(g))))
        by_doc = np.array([values[keep & (doc == i)].sum(0) for i in np.unique(doc)])
        sums = by_doc.sum(0)
        rng = np.random.default_rng(48)
        boot = by_doc[rng.integers(len(by_doc), size=(5000, len(by_doc)))].sum(1)
        ci = np.percentile(boot[:, :2] / boot[:, 2:], [2.5, 97.5], axis=0)
        print(
            label,
            keep.sum(),
            "mean centered noise, mean exp(-G)",
            (sums[:2] / sums[2]).round(4),
            "topic bootstrap",
            ci.T.round(4).tolist(),
        )


def replay(data):
    features, group, parent, hit, start = (
        data[k] for k in ("X", "G", "P", "Y", "starts")
    )
    doc, _, clean, strict = data["rounds"].T
    anchors = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(parent)]))
    assert np.all(
        (parent < 0)
        | ((parent < np.arange(len(parent))) & (anchors[parent] == anchors))
    )
    assert np.all((parent < 0) | ~hit | hit[parent])
    logits = (features[:, [*range(9), 17]] * WEIGHTS[group]).sum(1)
    reach = 1 / (1 + np.exp(-logits))
    for i, p in enumerate(parent):
        if p >= 0:
            reach[i] *= reach[p]
    order = np.lexsort((-reach, anchors))
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order)) - start[anchors]
    base = (rank < 8) & ((rank == 0) | (reach >= 0.19))

    def count(picked):
        return np.add.reduceat(picked.astype(int), start)

    n, t, available = count(base), count(base & hit), count(hit)
    cumulative = np.zeros((len(start), 9))
    valid = rank < 8
    cumulative[anchors[valid], rank[valid] + 1] = reach[valid]
    opt = np.argmax(cumulative.cumsum(1) - 0.034 * COST, axis=1)
    for name, mask in [("strict", strict.astype(bool)), ("window", clean.astype(bool))]:
        print(name, mask.sum(), "rounds in", len(np.unique(doc[mask])), "topics")
        print("early stops, missing, omitted within budget, exhausted budget")
        for k in range(4):
            stop = mask & (t == k)
            print(
                k,
                stop.sum(),
                (stop & (available == k)).sum(),
                (stop & (available > k) & (n > k)).sum(),
                (stop & (available > k) & (n == k)).sum(),
            )

        def stats(label, kept, drafts, mask=mask):
            rate = (1 + kept[mask]).sum() / COST[drafts[mask]].sum()
            ref = (1 + t[mask]).sum() / COST[n[mask]].sum()
            print(
                f"{label:24} commits {1 + kept[mask].mean():.4f} "
                f"drafts {drafts[mask].mean():.4f} relative {rate / ref - 1:+.2%}"
            )

        stats("R47", t, n)
        stats("modeled price", count(hit & (rank < opt[anchors])), opt)
        stats("perfect same budget", np.minimum(n, available), n)
        stats("perfect prune only", t, t)
        stats("perfect choice and prune", available, available)
        stats("perfect expanded pool", np.minimum(n, data["upper"][:, 5]), n)


def requirements():
    # Verify time from R46 at 2.2 GHz. Add exposed draft, sync and other costs.
    verify = np.array([43.45, 52.88, 60.38, 64.52, 69.76, 75.17, 79.39, 82.56, 86.32])
    for overhead in [7, 10, 13]:
        for target in [31.951 * 1.15, 31.951 * 1.20]:
            best = None
            for k in range(1, len(verify)):
                required = (verify[k] + overhead) * target / 1000
                if required > k + 1:
                    continue
                lo, hi = 0.0, 1.0
                for _ in range(45):
                    p = (lo + hi) / 2
                    if sum(p**i for i in range(k + 1)) < required:
                        lo = p
                    else:
                        hi = p
                best = min(best or (1.0,), (hi, k, required))
            prob, drafts, commits = best
            print(
                f"{overhead}ms overhead at {target:.2f} t/s requires "
                f"{commits:.3f} commits with {drafts} drafts at {prob:.2%} constant conditional hit"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path("docs/c1_48"))
    args = parser.parse_args()
    predictability(np.load(args.directory / "draws.npy"))
    with np.load(args.directory / "r47.npz") as trace:
        replay(trace)
    requirements()
