"""Repeated CPU placement replay with the original and vendored planners."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
from statistics import fmean

import numpy as np
import torch

from ReplicaPace.planner import SEARCH_BACKEND

from .placement import (
    DETECTOR_POLICIES, POLICIES, PlacementPolicy, add_planning_arguments, imbalance, live_slots_changed,
    validate_planning,
)
from .workloads import (
    add_traffic_arguments, count_experts, percentiles, recovery, shifts, traffic,
    validate_traffic,
)


def assert_copies(before, placement, world, slots, experts):
    """Verify every changed non-empty slot has a valid unique copy and all experts stay reachable."""
    layout = placement.layout
    expected = (layout >= 0) & (layout != before)
    destinations = torch.zeros_like(expected)
    for layer, sr, ss, dr, ds, expert in placement.tasks:
        assert 0 <= sr < world and 0 <= dr < world and 0 <= ss < slots and 0 <= ds < slots
        dst = dr * slots + ds
        assert not destinations[layer, dst]
        assert before[layer, sr * slots + ss].item() == layout[layer, dst].item() == expert
        destinations[layer, dst] = True
    assert torch.equal(expected, destinations)
    present = torch.zeros((layout.shape[0], experts + 1), dtype=torch.bool)
    present.scatter_(1, layout + 1, True)
    assert present[:, 1:].all()


def _record_plan(before, placement, step, slot_bytes):
    moved = live_slots_changed(before, placement.layout)
    peer = sum(sr != dr for _, sr, _, dr, _, _ in placement.tasks)
    return {
        "snapshot_step": step,
        "planner_ms": placement.planner_ms,
        "layout_changed": not torch.equal(before, placement.layout),
        "copy_slots": moved,
        "peer_slots": peer,
        "copy_bytes": moved * slot_bytes,
        "peer_bytes": peer * slot_bytes,
        "layout_sha256": hashlib.sha256(placement.layout.numpy().tobytes()).hexdigest(),
    }


def _build_summary(plans, ratios, changes, args):
    tail_len = max(1, len(ratios) // 4)
    return {
        "copy_slots": sum(p["copy_slots"] for p in plans),
        "peer_slots": sum(p["peer_slots"] for p in plans),
        "copy_bytes": sum(p["copy_bytes"] for p in plans),
        "peer_bytes": sum(p["peer_bytes"] for p in plans),
        "layouts_changed": sum(p["layout_changed"] for p in plans),
        "attempts": len(plans),
        "planner_ms": percentiles([p["planner_ms"] for p in plans]),
        "mean_max_over_mean": fmean(ratios),
        "final_quarter_max_over_mean": fmean(ratios[-tail_len:]),
        "recovery": recovery(ratios, changes, args.recovery_target, args.recovery_window),
    }


def run(args, world, pattern, seed, name):
    """Replay one traffic trace and policy on CPU and return step, plan, and summary metrics."""
    policy = PlacementPolicy(args, world, name)
    changes = shifts(args, pattern)
    rows, plans = [], []
    for step, logical_ids in enumerate(traffic(args, world, pattern, seed)):
        counts = count_experts(logical_ids, args.experts)
        layer_ratios = imbalance(policy.layout, counts, world)
        rows.append({
            "step": step,
            "mean_max_over_mean": layer_ratios.mean().item(),
            "worst_max_over_mean": layer_ratios.max().item(),
        })
        result = policy.observe(counts, step)
        if result is None:
            continue
        assert_copies(policy.layout, result, world, policy.slots, args.experts)
        plans.append(_record_plan(policy.layout, result, step, args.slot_bytes))
        policy.layout = result.layout

    ratios = [row["mean_max_over_mean"] for row in rows]
    return {
        "ep_size": world,
        "pattern": pattern,
        "seed": seed,
        "policy": name,
        "steps": rows,
        "plans": plans,
        "summary": _build_summary(plans, ratios, changes, args),
    }


def _assert_deterministic(first_run, second_run):
    assert first_run["steps"] == second_run["steps"]
    for first, second in zip(first_run["plans"], second_run["plans"], strict=True):
        assert all(first[key] == second[key] for key in first if key != "planner_ms")


def main():
    """CLI entry point for running CPU placement replay experiments."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_traffic_arguments(parser)
    add_planning_arguments(parser)
    parser.add_argument("--ep-sizes", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--policies", choices=POLICIES + DETECTOR_POLICIES,
                        nargs="+", default=list(POLICIES + DETECTOR_POLICIES))
    parser.add_argument("--slot-bytes", type=int, default=3 * 512 * 2048 * 2)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--verify-determinism", action="store_true")
    parser.add_argument("--out", default="results/planner_replay.json")
    args = parser.parse_args()
    for world in args.ep_sizes:
        validate_traffic(args, world)
    validate_planning(args)
    if args.slot_bytes < 1 or args.threads < 1:
        parser.error("slot bytes and CPU threads must be positive")
    torch.set_num_threads(args.threads)

    runs = []
    for world in args.ep_sizes:
        for pattern in args.patterns:
            for seed in args.seeds:
                for policy in args.policies:
                    result = run(args, world, pattern, seed, policy)
                    if args.verify_determinism:
                        _assert_deterministic(result, run(args, world, pattern, seed, policy))
                    runs.append(result)
            print(f"EP={world} {pattern}: {len(args.seeds)} seeds, {len(args.policies)} policies",
                  flush=True)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "cpu_placement_replay",
        "config": vars(args),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cost_search": SEARCH_BACKEND,
            "platform": platform.platform(),
        },
        "runs": runs,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
