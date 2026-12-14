"""Placement invariants for the cost-aware redundant-slot planner.

Run: python tests/test_planner.py
"""
import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from ReplicaPace import planner
from ReplicaPace.planner import (
    plan_cost_aware_redundant,
    rank_load,
    static_phy2log,
)


def check_inverse(phy2log, log2phy, logcnt):
    for layer in range(phy2log.shape[0]):
        for slot in range(phy2log.shape[1]):
            expert = int(phy2log[layer, slot])
            if expert < 0:
                continue
            replicas = [int(x) for x in log2phy[layer, expert] if x >= 0]
            assert slot in replicas, f"slot {slot} missing from expert {expert}"
        for expert in range(logcnt.shape[1]):
            replicas = [int(x) for x in log2phy[layer, expert] if x >= 0]
            assert len(replicas) == int(logcnt[layer, expert])
            assert len(set(replicas)) == len(replicas)
            for slot in replicas:
                assert int(phy2log[layer, slot]) == expert


def test_cost_aware_preserves_replica_slots():
    ranks, epr, red = 4, 2, 2
    spr = epr + red
    previous = static_phy2log(1, ranks, epr, red)
    previous[0, spr + epr + 1] = 0
    weight = torch.ones(1, ranks * epr)
    weight[0, 0] = 100

    layout, inverse, counts, tasks = plan_cost_aware_redundant(
        weight, ranks, epr, red, previous)
    assert int(layout[0, spr + epr + 1]) == 0
    assert int(layout[0, spr + epr]) == -1
    assert int(counts[0, 0]) == ranks
    assert len(tasks) == 2
    assert all(task.dst_rank in (2, 3) and task.expert == 0 for task in tasks)
    check_inverse(layout, inverse, counts)
    unchanged, _, _, repeated_tasks = plan_cost_aware_redundant(
        weight, ranks, epr, red, layout)
    assert torch.equal(unchanged, layout) and repeated_tasks == []


def test_cost_aware_replaces_full_rank_replica():
    ranks, epr, red = 2, 2, 1
    previous = static_phy2log(1, ranks, epr, red)
    previous[0, -1] = 0
    weight = torch.tensor([[1.0, 100.0, 1.0, 1.0]])
    result, _, _, tasks = plan_cost_aware_redundant(
        weight, ranks, epr, red, previous, max_copy_slots=1,
    )
    assert int(result[0, -1]) == 1
    assert tasks == [(0, 0, 1, 1, 2, 1)]
    assert rank_load(result, weight, ranks).max() < rank_load(previous, weight, ranks).max()


def test_cost_aware_removes_replica_with_zero_copy_budget():
    ranks, epr, red = 2, 2, 1
    previous = static_phy2log(1, ranks, epr, red)
    previous[0, -1] = 0
    weight = torch.ones(1, ranks * epr)
    result, _, _, tasks = plan_cost_aware_redundant(
        weight, ranks, epr, red, previous, max_copy_slots=0,
    )
    assert tasks == [] and int(result[0, -1]) == -1
    assert rank_load(result, weight, ranks).max() < rank_load(previous, weight, ranks).max()


def test_cost_aware_budget_layer_selection_and_determinism():
    for ranks in (2, 4, 8):
        epr, red = 4, 2
        weight = torch.rand(4, ranks * epr, generator=torch.Generator().manual_seed(9))
        weight[:, 0] += 20
        previous = static_phy2log(4, ranks, epr, red)
        options = dict(layers=[2, 0], max_copy_slots=2)
        layout, inverse, counts, tasks = plan_cost_aware_redundant(
            weight, ranks, epr, red, previous, **options,
        )
        repeated = plan_cost_aware_redundant(weight, ranks, epr, red, previous, **options)
        assert torch.equal(layout, repeated[0]) and tasks == repeated[-1]
        assert torch.equal(layout[[1, 3]], previous[[1, 3]])
        assert {task.layer for task in tasks} <= {0, 2}
        assert len(tasks) == 2
        assert int(((layout >= 0) & (layout != previous)).sum()) == len(tasks)
        check_inverse(layout, inverse, counts)
        before = rank_load(previous, weight, ranks).amax(dim=1)
        after = rank_load(layout, weight, ranks).amax(dim=1)
        assert (after <= before).all() and (after < before).any()


def test_cost_aware_rejects_small_gain_and_expensive_copy():
    ranks, epr, red = 2, 1, 1
    previous = static_phy2log(1, ranks, epr, red)
    weight = torch.tensor([[10.0, 4.99]])
    _, _, _, candidate = plan_cost_aware_redundant(
        weight, ranks, epr, red, previous,
        max_copy_slots=1, min_gain=0.0, migration_penalty=0.0,
    )
    assert len(candidate) == 1
    for options in (dict(min_gain=0.005, migration_penalty=0.0),
                    dict(min_gain=0.0, migration_penalty=0.002)):
        layout, _, _, tasks = plan_cost_aware_redundant(
            weight, ranks, epr, red, previous, max_copy_slots=1, **options,
        )
        assert torch.equal(layout, previous) and tasks == []


def test_cost_aware_rejects_unsafe_previous_layout():
    ranks, epr, red = 2, 1, 1
    previous = static_phy2log(1, ranks, epr, red)
    previous[0, 1] = 0
    try:
        plan_cost_aware_redundant(torch.ones(1, ranks * epr), ranks, epr, red, previous)
    except ValueError as error:
        assert "duplicate" in str(error)
        return
    raise AssertionError("expected a duplicate replica to be rejected")


def test_search_parity_on_hotspot_changes():
    """Exercise tie order, evictions and the global budget across successive plans."""
    gen = torch.Generator().manual_seed(71)
    for ranks in (2, 3, 4, 8):
        old = static_phy2log(3, ranks, 4, 2)
        for step in range(12):
            counts = torch.randint(0, 12, (3, ranks * 4), generator=gen)
            counts[:, step % counts.size(1)] += 60
            options = dict(
                layers=[2, 0, 1],
                max_copy_slots=(None, 0, 1, 5)[step % 4],
                migration_penalty=(0, 0.002, 0.1)[step % 3],
            )
            result = plan_cost_aware_redundant(counts, ranks, 4, 2, old, **options)
            with patch.object(planner, "_search_moves", planner._search_numpy):
                reference = plan_cost_aware_redundant(counts, ranks, 4, 2, old, **options)
            assert all(torch.equal(a, b) for a, b in zip(result[:3], reference[:3]))
            assert result[3] == reference[3]
            old = result[0]


if __name__ == "__main__":
    functions = [(name, value) for name, value in sorted(globals().items())
                 if name.startswith("test_")]
    failed = 0
    for name, function in functions:
        try:
            function()
            print(f"PASS {name}")
        except Exception as error:
            failed += 1
            print(f"FAIL {name}: {type(error).__name__}: {error}")
    print(f"\n{len(functions) - failed}/{len(functions)} passed")
    sys.exit(1 if failed else 0)
