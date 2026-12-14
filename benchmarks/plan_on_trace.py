"""Planner replay on real traces: incremental plan vs vendored official EPLB,
weights = phase counts normalized to TOKENS routed tokens per layer.

Writes results/stage5_plan.json and results/qwen3_6_layer_skew_heatmap.png
(per-layer Max/Mean: static on A, static on B, ReplicaPace-replanned on B).
"""
import json, os, sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ReplicaPace.planner import (plan_cost_aware_redundant, rank_load,
                               static_phy2log)
from ReplicaPace.eplb_official import rebalance_experts

L, R, EPR, RED, E = 40, 8, 32, 4, 256
TOKENS = 64
SLOT_BYTES = 3 * 2048 * 512 * 2


def maxmean(p2l, w):
    load = rank_load(p2l, w, R)
    return load.max(-1).values / load.mean(-1)


def weights_of(counts):
    # normalize each layer to TOKENS routed assignments per step
    return counts / counts.sum(-1, keepdim=True) * TOKENS


def main():
    d = torch.load("results/router_traces.pt", map_location="cpu", weights_only=True)
    wA = weights_of(d["phases"]["phaseA_code"]["counts"])
    wB = weights_of(d["phases"]["phaseB_math_wiki"]["counts"])

    base = static_phy2log(L, R, EPR, RED)
    phy_a, _, _, _ = plan_cost_aware_redundant(wA, R, EPR, RED, prev_phy2log=base)
    phy_live, _, _, _ = plan_cost_aware_redundant(wB, R, EPR, RED, prev_phy2log=phy_a)
    off_a, _, _ = rebalance_experts(wA, R * (EPR + RED), 1, 1, R)
    off_b, _, _ = rebalance_experts(wB, R * (EPR + RED), 1, 1, R)

    def measure(weights, before, after):
        ratios = maxmean(after, weights)
        moved = ((after != before) & (after >= 0)).count_nonzero().item()
        return dict(maxmean=ratios.mean().item(), worst_layer=ratios.max().item(),
                    moved=moved, gb=round(moved * SLOT_BYTES / 1e9, 2))

    # Each policy starts phase B with its own phase-A placement.
    rows = {
        "static on A": measure(wA, base, base),
        "static on B": measure(wB, base, base),
        "ReplicaPace plan@A": measure(wA, base, phy_a),
        "ReplicaPace A->B": measure(wB, phy_a, phy_live),
        "DeepSeek plan@A": measure(wA, base, off_a),
        "DeepSeek A->B": measure(wB, off_a, off_b),
    }

    print(f"{'policy':<24}{'Max/Mean':>10}{'worst layer':>13}{'slots moved':>13}"
          f"{'GB':>8}")
    for k, v in rows.items():
        print(f"{k:<24}{v['maxmean']:>10.3f}{v['worst_layer']:>13.3f}"
              f"{v['moved']:>13}{v['gb']:>8}")

    mm = {
        "A_static": maxmean(base, wA).tolist(),
        "B_static": maxmean(base, wB).tolist(),
        "B_replicapace": maxmean(phy_live, wB).tolist(),
    }
    os.makedirs("results", exist_ok=True)
    with open("results/stage5_plan.json", "w") as f:
        json.dump(dict(rows=rows, heatmap=mm), f, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    M = np.array([mm["A_static"], mm["B_static"], mm["B_replicapace"]]).T
    fig, ax = plt.subplots(figsize=(5.4, 8))
    im = ax.imshow(M, aspect="auto", cmap="magma", vmin=1.0, vmax=2.8)
    ax.set_yticks(range(0, L, 5))
    ax.set_ylabel("MoE layer")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Phase A\n(code), static", "Phase B\n(math/wiki), static",
                        "Phase B, after\nReplicaPace re-plan"], fontsize=8)
    for i in range(3):
        for j in range(L):
            ax.text(i, j, f"{M[j, i]:.2f}", ha="center", va="center",
                    fontsize=4.5, color="w")
    ax.set_title("Per-layer Max/Mean rank load, real router traces\n"
                 "(1.0 = perfect balance)", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig("results/qwen3_6_layer_skew_heatmap.png", dpi=150)
    print("wrote results/qwen3_6_layer_skew_heatmap.png")


if __name__ == "__main__":
    main()
