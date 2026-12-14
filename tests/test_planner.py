"""Placement invariants for the legacy and cost-aware planners.

Run: python tests/test_planner.py
"""
import sys, os
from unittest.mock import patch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from ReplicaPace import planner
from ReplicaPace.planner import (
    plan_cost_aware_redundant,
    plan_incremental_redundant,
    rank_load,
    static_phy2log,
    log2phy_from_phy2log,
)

R, EPR, RED = 8, 32, 4
SPR = EPR + RED
E = R * EPR
NPHY = R * SPR


def skewed(num_layers, alpha=1.1, seed=0):
    """Zipf-skewed load, like a real hot-expert distribution."""
    g = torch.Generator().manual_seed(seed)
    base = 1.0 / torch.arange(1, E + 1).float() ** alpha
    w = torch.empty(num_layers, E)
    for l in range(num_layers):
        perm = torch.randperm(E, generator=g)
        w[l] = base[perm] * (0.5 + torch.rand(E, generator=g))
    return w * 1e4


def check_inverse(phy2log, log2phy, logcnt):
    for l in range(phy2log.shape[0]):
        for s in range(phy2log.shape[1]):
            e = int(phy2log[l, s])
            if e < 0:
                continue
            reps = [int(x) for x in log2phy[l, e] if x >= 0]
            assert s in reps, f"slot {s} (expert {e}) missing in log2phy"
        for e in range(logcnt.shape[1]):
            reps = [int(x) for x in log2phy[l, e] if x >= 0]
            assert len(reps) == int(logcnt[l, e]), (e, reps, int(logcnt[l, e]))
            assert len(set(reps)) == len(reps)
            for s in reps:
                assert int(phy2log[l, s]) == e


def test_base_slots_frozen():
    w = skewed(40)
    phy2log, _, _, _ = plan_incremental_redundant(w)
    assert phy2log.shape == (40, NPHY)
    for r in range(R):
        block = phy2log[:, r * SPR:r * SPR + EPR]
        expect = torch.arange(r * EPR, (r + 1) * EPR).expand(40, EPR)
        assert torch.equal(block, expect), f"base slots of rank {r} moved"


def test_inverse_consistency():
    phy2log, log2phy, logcnt, _ = plan_incremental_redundant(skewed(6))
    check_inverse(phy2log, log2phy, logcnt)


def test_improves_imbalance():
    w = skewed(40)
    l0 = rank_load(static_phy2log(40), w)
    phy2log, _, _, _ = plan_incremental_redundant(w)
    l1 = rank_load(phy2log, w)
    r0 = (l0.max(-1).values / l0.mean(-1)).mean()
    r1 = (l1.max(-1).values / l1.mean(-1)).mean()
    assert r1 < r0 * 0.75, (r0.item(), r1.item())
    assert torch.allclose(l1.sum(-1), l0.sum(-1), rtol=1e-5)


def test_no_duplicate_on_rank():
    phy2log, _, _, _ = plan_incremental_redundant(skewed(40))
    for r in range(R):
        block = phy2log[:, r * SPR:(r + 1) * SPR]
        for l in range(block.shape[0]):
            vals = [int(v) for v in block[l] if v >= 0]
            assert len(set(vals)) == len(vals), f"rank {r} layer {l} duplicate"


def test_copy_tasks_are_valid():
    phy2log, _, _, tasks = plan_incremental_redundant(skewed(4))
    assert len(tasks) > 0
    seen = set()
    for l, src_rank, src_slot, dst_rank, dst_slot, e in tasks:
        assert src_rank == e // EPR and src_slot == e % EPR
        assert src_rank != dst_rank
        assert EPR <= dst_slot < SPR
        assert int(phy2log[l, dst_rank * SPR + dst_slot]) == e
        key = (l, dst_rank, dst_slot)
        assert key not in seen
        seen.add(key)


def test_diff_mode_no_change():
    phy2log, _, _, _ = plan_incremental_redundant(skewed(4))
    _, _, _, tasks2 = plan_incremental_redundant(skewed(4), prev_phy2log=phy2log)
    assert tasks2 == []


def test_diff_mode_after_drift():
    phy2log1, _, _, _ = plan_incremental_redundant(skewed(4, seed=1))
    _, _, _, tasks = plan_incremental_redundant(skewed(4, seed=2), prev_phy2log=phy2log1)
    assert 0 < len(tasks) <= R * RED * 4


def test_layers_restricts_what_is_replanned():
    """Only the named layers may change; the rest keep prev_phy2log exactly,
    so a balanced layer cannot churn just because another one went hot."""
    w1, w2 = skewed(4, seed=1), skewed(4, seed=2)
    prev, _, _, _ = plan_incremental_redundant(w1)
    phy2log, _, _, tasks = plan_incremental_redundant(w2, prev_phy2log=prev, layers=[1])
    assert torch.equal(phy2log[[0, 2, 3]], prev[[0, 2, 3]]), "untouched layer moved"
    assert {t[0] for t in tasks} <= {1}, tasks
    full, _, _, _ = plan_incremental_redundant(w2, prev_phy2log=prev)
    assert torch.equal(phy2log[1], full[1]), "layer 1 differs from a full re-plan"


def test_replan_never_regresses_a_layer():
    """Re-planning on drifted statistics must not hand back a layer whose peak
    rank load got worse; the greedy is free to land there, we just refuse it."""
    w1 = skewed(6, seed=1)
    prev, _, _, _ = plan_incremental_redundant(w1)
    w2 = w1 * (1 + 0.05 * torch.randn(w1.shape,
                                      generator=torch.Generator().manual_seed(3))).clamp(min=0.1)
    phy2log, _, _, _ = plan_incremental_redundant(w2, prev_phy2log=prev)
    before = rank_load(prev, w2).max(-1).values
    after = rank_load(phy2log, w2).max(-1).values
    assert (after <= before + 1e-6).all(), (before, after)
    unchanged = (phy2log == prev).all(-1)
    assert unchanged.any(), "test is vacuous: every layer improved"


def test_layers_empty_is_a_no_op():
    prev, _, _, _ = plan_incremental_redundant(skewed(4, seed=1))
    phy2log, _, _, tasks = plan_incremental_redundant(
        skewed(4, seed=2), prev_phy2log=prev, layers=[])
    assert torch.equal(phy2log, prev) and tasks == []


def test_uniform_weight_no_replica():
    """Replication cannot help uniform load, so nothing should move."""
    w = torch.ones(3, E)
    phy2log, log2phy, logcnt, tasks = plan_incremental_redundant(w)
    assert tasks == []
    assert (logcnt == 1).all()
    for r in range(R):
        assert (phy2log[:, r * SPR:r * SPR + EPR] >= 0).all()
        assert (phy2log[:, r * SPR + EPR:(r + 1) * SPR] == -1).all(), "unused slots must stay -1"
    l = rank_load(phy2log, w)
    assert torch.allclose(l, torch.full_like(l, l[0, 0]))


def test_boundary_max_replicas():
    """An ultra-hot expert spreads to every other rank; peak load keeps dropping."""
    w = torch.zeros(2, E)
    w[:, 0] = 1e6
    w[:, 1:] = 1.0
    phy2log, log2phy, logcnt, _ = plan_incremental_redundant(w)
    assert (logcnt[:, 0] == R).all(), logcnt[:, 0].tolist()
    for r in range(R):
        vals = [int(v) for v in phy2log[0, r * SPR:(r + 1) * SPR] if v >= 0]
        assert len(set(vals)) == len(vals)
    base = rank_load(static_phy2log(2), w)
    after = rank_load(phy2log, w)
    assert after[0, 0] < base[0, 0] / 7


def test_single_hot_expert_rank_bound():
    """All redundant slots used on the single hottest expert still cannot exceed 8 replicas."""
    w = torch.zeros(1, E)
    w[0, 0] = 1e7
    phy2log, _, logcnt, tasks = plan_incremental_redundant(w)
    assert int(logcnt[0, 0]) == R
    assert len(tasks) <= R * RED


def test_rank_capacity_respected():
    """Regression: the greedy must stop offering a rank once its redundant slots are full.

    An earlier version only checked "does this rank already hold e" and happily
    assigned 7 replicas to a rank with 4 slots; the assembly step then silently
    truncated them, so the planner optimised a layout it did not actually emit.
    """
    for alpha, seed in [(0.8, 0), (1.1, 1), (2.0, 2)]:
        w = skewed(8, alpha=alpha, seed=seed)
        phy2log, _, logcnt, _ = plan_incremental_redundant(w)
        for l in range(w.shape[0]):
            for r in range(R):
                block = [int(v) for v in phy2log[l, r * SPR:(r + 1) * SPR]]
                base = set(range(r * EPR, (r + 1) * EPR))
                extra = [e for e in block if e >= 0 and e not in base]
                assert len(extra) <= RED, (
                    f"alpha={alpha} layer {l} rank {r}: {len(extra)} extras > {RED}")
        # every replica counted in logcnt must exist in the layout
        assert int(logcnt.sum()) == int((phy2log >= 0).sum())


def test_shape_mismatch_raises():
    try:
        plan_incremental_redundant(torch.ones(2, E - 1))
    except AssertionError:
        return
    raise AssertionError("expected AssertionError on wrong num_experts")


def test_log2phy_helper_matches():
    phy2log, log2phy, logcnt, _ = plan_incremental_redundant(skewed(2))
    p2l, l2p, lc = log2phy_from_phy2log(phy2log, E)
    assert torch.equal(p2l, phy2log)
    assert l2p.shape == log2phy.shape
    assert torch.equal(l2p[l2p >= 0], log2phy[l2p >= 0])
    assert torch.equal(lc, logcnt)


def test_negative_load_raises():
    w = torch.full((1, E), -1.0)
    try:
        plan_incremental_redundant(w)
    except AssertionError:
        return
    raise AssertionError("expected AssertionError on negative weight")


def test_cost_aware_preserves_replica_slots():
    ranks, epr, red = 4, 2, 2
    spr = epr + red
    previous = static_phy2log(1, ranks, epr, red)
    previous[0, spr + epr + 1] = 0
    weight = torch.ones(1, ranks * epr)
    weight[0, 0] = 100

    layout, inverse, counts, tasks = plan_cost_aware_redundant(weight, ranks, epr, red, previous)
    assert int(layout[0, spr + epr + 1]) == 0
    assert int(layout[0, spr + epr]) == -1
    assert int(counts[0, 0]) == ranks
    assert len(tasks) == 2
    assert all(task.dst_rank in (2, 3) and task.expert == 0 for task in tasks)
    check_inverse(layout, inverse, counts)
    unchanged, _, _, repeated_tasks = plan_cost_aware_redundant(weight, ranks, epr, red, layout)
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
        assert {t[0] for t in tasks} <= {0, 2}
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
            opts = dict(layers=[2, 0, 1], max_copy_slots=(None, 0, 1, 5)[step % 4],
                        migration_penalty=(0, 0.002, 0.1)[step % 3])
            result = plan_cost_aware_redundant(counts, ranks, 4, 2, old, **opts)
            with patch.object(planner, "_search_moves", planner._search_numpy):
                reference = plan_cost_aware_redundant(counts, ranks, 4, 2, old, **opts)
            assert all(torch.equal(a, b) for a, b in zip(result[:3], reference[:3]))
            assert result[3] == reference[3]
            old = result[0]


if __name__ == "__main__":
    fns = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as ex:
            failed += 1
            print(f"FAIL {name}: {type(ex).__name__}: {ex}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
