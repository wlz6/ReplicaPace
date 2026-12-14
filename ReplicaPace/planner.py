"""Pinned-Base incremental and cost-aware redundant-slot planners."""
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch


class CopyTask(NamedTuple):
    """Slots are local to one rank and layer.

    Global routes use rank * slots_per_rank + slot. The weight pool on a
    single rank uses layer * slots_per_rank + slot.
    """
    layer: int
    src_rank: int
    src_slot: int
    dst_rank: int
    dst_slot: int
    expert: int


def static_phy2log(num_layers: int, num_ranks: int = 8, experts_per_rank: int = 32,
                   redundant_per_rank: int = 4) -> torch.Tensor:
    """Baseline layout -> [L, R*(epr+red)]: rank r holds [r*epr, (r+1)*epr), rest -1."""
    spr = experts_per_rank + redundant_per_rank
    phy2log = torch.full((num_layers, num_ranks * spr), -1, dtype=torch.int64)
    for r in range(num_ranks):
        phy2log[:, r * spr:r * spr + experts_per_rank] = torch.arange(
            r * experts_per_rank, (r + 1) * experts_per_rank)
    return phy2log


def log2phy_from_phy2log(phy2log: torch.Tensor, num_experts: int
                         ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """phy2log [L, S] -> (phy2log, log2phy [L, E, C] int32, logcnt [L, E]).

    Replica k of expert e is the k-th slot holding it, in slot order.
    """
    num_layers, num_slots = phy2log.shape
    valid = phy2log >= 0
    e = phy2log.clamp(min=0)
    logcnt = torch.zeros(num_layers, num_experts, dtype=torch.int64)
    logcnt.scatter_add_(-1, e, valid.to(torch.int64))
    maxcnt = max(int(logcnt.max()), 1)

    # Group the slots by expert, keeping slot order inside a group; a group
    # starts where the experts before it end, so a slot's position minus that
    # start is its replica index.
    key = torch.where(valid, e, torch.full_like(e, num_experts))
    order = torch.argsort(key, dim=1, stable=True)                      # [L, S]
    grouped = key.gather(1, order)
    starts = logcnt.cumsum(-1) - logcnt                                 # [L, E]
    pos = torch.arange(num_slots).expand(num_layers, -1)
    k = pos - starts.gather(1, grouped.clamp(max=num_experts - 1))      # [L, S]

    # one trash column per expert absorbs the empty slots, then gets sliced off
    width = maxcnt + 1
    out = torch.full((num_layers, num_experts * width), -1, dtype=torch.int32)
    dst = torch.where(grouped < num_experts, grouped * width + k,
                      torch.full_like(k, num_experts * width - 1))
    out.scatter_(1, dst, order.int())
    log2phy = out.view(num_layers, num_experts, width)[..., :maxcnt].contiguous()
    return phy2log, log2phy, logcnt


def rank_load(phy2log: torch.Tensor, weight: torch.Tensor, num_ranks: int = 8) -> torch.Tensor:
    """phy2log [L, S], weight [L, E] -> load [L, R]; replica of e carries w[e]/logcnt[e]."""
    num_layers, num_slots = phy2log.shape
    slots = num_slots // num_ranks
    w = weight.float()
    valid = phy2log >= 0
    logcnt = torch.zeros(num_layers, w.shape[1])
    logcnt.scatter_add_(-1, phy2log.clamp(min=0), valid.float())
    per_replica = (w / logcnt.clamp(min=1)).gather(-1, phy2log.clamp(min=0)) * valid
    return per_replica.view(num_layers, num_ranks, slots).sum(-1)


def _plan_layer(w: np.ndarray, num_ranks: int, epr: int, red: int) -> List[int]:
    """Greedy plan for ONE layer; returns slot->expert (=-1 for unused redundant slots).

    Adding a replica of e to rank r costs w[e]/(c+1) on r and relieves
    w[e]/(c*(c+1)) on each rank already holding e. A move is accepted only if it
    lowers the global max rank load, so uniformly distributed traffic correctly
    gets no replicas (replication cannot help there) while skewed traffic does.

    w is [E]; returns [S] with slot -> expert.
    """
    spr = epr + red
    num_experts = num_ranks * epr
    cnt = np.ones(num_experts)
    holds = np.zeros((num_ranks, num_experts), dtype=bool)
    for r in range(num_ranks):
        holds[r, r * epr:(r + 1) * epr] = True
    load = holds.astype(np.float64) @ w               # [R]
    free = np.full(num_ranks, red, dtype=np.int64)

    for _ in range(num_ranks * red):
        cur_max = load.max()
        add = w / (cnt + 1.0)
        rel = w / (cnt * (cnt + 1.0))
        # after[e] is an independent hypothetical: rank loads if only e were replicated
        after = load[None, :] - rel[:, None] * holds.T           # [E, R]
        # peak[e, r] = global max rank load if e's new replica lands on r
        peak = np.maximum(after.max(axis=1)[:, None], after + add[:, None])
        peak[holds.T] = np.inf
        peak[:, free == 0] = np.inf
        e, r = divmod(int(np.argmin(peak)), num_ranks)
        if not np.isfinite(peak[e, r]) or peak[e, r] >= cur_max - 1e-9:
            break
        load = after[e].copy()
        load[r] += add[e]
        holds[r, e] = True
        cnt[e] += 1
        free[r] -= 1

    row = [-1] * (num_ranks * spr)
    for r in range(num_ranks):
        row[r * spr:r * spr + epr] = list(range(r * epr, (r + 1) * epr))
        extra = [e for e in np.flatnonzero(holds[r]) if not r * epr <= e < (r + 1) * epr]
        assert len(extra) <= red, f"rank {r} overflowed: {len(extra)} > {red}"
        for i, e in enumerate(extra):
            row[r * spr + epr + i] = int(e)
    return row


def _diff_tasks(phy2log: torch.Tensor, prev: Optional[torch.Tensor], num_ranks: int,
                epr: int, red: int) -> List[CopyTask]:
    """Copy task per redundant slot differing from `prev`. Base slots are never
    scanned; the source is a constant, e's base replica at rank e//epr slot e%epr.
    dst_slot is rank-local, in [epr, epr+red)."""
    spr = epr + red
    num_layers = phy2log.shape[0]
    cur = phy2log.view(num_layers, num_ranks, spr)[..., epr:]       # [L, R, red]
    hit = cur >= 0
    if prev is not None:
        hit = hit & (cur != prev.view(num_layers, num_ranks, spr)[..., epr:])
    lri = hit.nonzero()                                             # [N, 3], row-major
    e = cur[hit]
    return list(map(CopyTask, lri[:, 0].tolist(), (e // epr).tolist(), (e % epr).tolist(),
                    lri[:, 1].tolist(), (lri[:, 2] + epr).tolist(), e.tolist()))


def attempted_layers(layers, previous, layout, tasks, budget):
    """Exclude layers starved by the copy cap from the detector's cooldown."""
    if not budget or len(tasks) < budget:
        return layers
    charged = {task.layer for task in tasks}
    last = max(i for i, layer in enumerate(layers) if layer in charged)
    # Later layers can still drop replicas without spending a copy.
    changed = (layout != previous).any(-1).tolist()
    return [layer for i, layer in enumerate(layers) if i <= last or changed[layer]]


def plan_incremental_redundant(weight: torch.Tensor, num_ranks: int = 8,
                               experts_per_rank: int = 32, redundant_per_rank: int = 4,
                               prev_phy2log: Optional[torch.Tensor] = None,
                               layers: Optional[Sequence[int]] = None
                               ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[CopyTask]]:
    """Pinned-Base planner. Base slots are frozen (rank r keeps [r*epr, (r+1)*epr)),
    so only the trailing redundant slots are planned and an expert gets at most
    num_ranks replicas. Layers are independent.

    weight [L, E] -> phy2log [L, S], log2phy [L, E, C], logcnt [L, E], copy tasks.

    layers  which ones to re-plan; the rest keep prev_phy2log. A re-planned
            layer is also kept only if it beats the one it replaces.
    """
    weight = weight.float().cpu()
    num_layers, num_experts = weight.shape
    assert num_experts == num_ranks * experts_per_rank, (
        f"num_experts {num_experts} != num_ranks*experts_per_rank {num_ranks * experts_per_rank}")
    assert (weight >= 0).all(), "expert load must be non-negative"

    phy2log = (static_phy2log(num_layers, num_ranks, experts_per_rank, redundant_per_rank)
               if prev_phy2log is None else prev_phy2log.clone())
    for l in range(num_layers) if layers is None else layers:
        row = _plan_layer(weight[l].numpy().astype(np.float64), num_ranks,
                          experts_per_rank, redundant_per_rank)
        phy2log[l] = torch.tensor(row, dtype=torch.int64)

    if prev_phy2log is not None:
        # Never hand back a layer worse than the one given. The greedy is not
        # stable, so re-planning on drifted statistics can land on a placement
        # that is no better and still costs a migration. Both are scored on the
        # same weights, so comparing the peak rank load is enough.
        old = rank_load(prev_phy2log, weight, num_ranks).max(-1).values
        new = rank_load(phy2log, weight, num_ranks).max(-1).values
        keep = new >= old                                     # ties keep prev
        phy2log[keep] = prev_phy2log[keep]

    tasks = _diff_tasks(phy2log, prev_phy2log, num_ranks, experts_per_rank, redundant_per_rank)
    phy2log, log2phy, logcnt = log2phy_from_phy2log(phy2log, num_experts)
    return phy2log, log2phy, logcnt, tasks


def _search_numpy(w, origin, holds, count, load, capacity, budget, penalty, tolerance):
    """Reference search without a compiler. The last expert is the empty-slot sentinel."""
    ranks, empty = len(load), len(w) - 1
    base = np.arange(empty + 1) // (empty // ranks) == np.arange(ranks)[:, None]
    copies = 0
    for _ in range(ranks * capacity):
        hot = load.argmax()
        peak = load[hot]

        # Off the bottleneck, only a replica of one of its experts can help.
        # On the bottleneck, allow swaps and pure removals but no pure additions.
        outgoing = holds & ~base
        outgoing[:, empty] = outgoing.sum(1) < capacity
        outgoing[hot, empty] = False
        incoming = ~holds & (w > 0)
        incoming[np.arange(ranks) != hot] &= holds[hot]
        incoming[hot, empty] = True

        # Enumerate (rank, old, new) in deterministic row-major order.
        dst, old = np.nonzero(outgoing)
        row, new = np.nonzero(incoming[dst])
        if not row.size:
            break
        dst, old = dst[row], old[row]
        writes = copies + ((new != empty) & ~origin[dst, new])
        writes -= (old != empty) & ~origin[dst, old]

        # Each current holder loses a share when adding a replica, and
        # recovers a share when removing one. Correct the destination separately.
        n = count.clip(min=1)
        added = w / (count + 1)
        removed = w / (count - 1).clip(min=1)
        add = (-added / n * holds)[:, new]
        drop = (removed / n * holds)[:, old]
        index = (dst, np.arange(len(dst)))
        add[index] += added[new]
        drop[index] -= removed[old]
        after = load[:, None] + add + drop
        peaks = after.max(axis=0)
        cost = np.where((writes <= budget) & (peaks < peak - tolerance),
                        peaks + penalty * writes, np.inf)
        best = cost.min()
        if not np.isfinite(best):
            break
        i = np.where(cost == best, writes, budget + 1).argmin()
        if (best, writes[i]) >= (peak + penalty * copies - tolerance, copies):
            break
        if old[i] != empty:
            holds[dst[i], old[i]] = False
            count[old[i]] -= 1
        if new[i] != empty:
            holds[dst[i], new[i]] = True
            count[new[i]] += 1
        copies = int(writes[i])
        load[:] = after[:, i]
    return copies


try:
    from replicapace_planner import search as _search_moves
except ModuleNotFoundError:
    _search_moves = _search_numpy

SEARCH_BACKEND = "numpy" if _search_moves is _search_numpy else "cpp"


def _materialize_layer_layout(
    previous: np.ndarray,
    holds: np.ndarray,
    origin: np.ndarray,
    epr: int,
) -> np.ndarray:
    """Emit the target layer layout while keeping surviving replicas in place."""
    # Keep surviving experts in their original slots and fill holes in expert
    # order so set distance matches the emitted DMA copy count.
    target = previous.copy()
    for rank, row in enumerate(target[:, epr:]):
        row[(row >= 0) & ~holds[rank, row]] = -1
        new_experts = np.flatnonzero(holds[rank] & ~origin[rank])
        row[np.flatnonzero(row == -1)[:new_experts.size]] = new_experts
    return target


def _search_redundant_layer(
    weight: np.ndarray,
    previous: np.ndarray,
    epr: int,
    budget: int,
    penalty: float,
    min_gain: float,
) -> Tuple[np.ndarray, int]:
    """Greedy cost-aware redundant-slot search for one layer."""
    ranks, slots = previous.shape
    extra_capacity = slots - epr
    if not extra_capacity or not weight.any():
        return previous, 0

    # Scale by max before normalizing to mean-rank units to avoid overflow.
    # The sentinel at index weight.size has no weight and is never held.
    w = np.append(weight / weight.max(), 0.0)
    w *= ranks / w.sum()
    origin = np.zeros((ranks, len(w)), dtype=bool)
    origin[np.arange(ranks)[:, None], previous] = True
    origin[:, -1] = False
    holds = origin.copy()
    count = holds.sum(axis=0, dtype=np.int64)
    load = holds @ (w / count.clip(min=1))
    initial_peak = float(load.max())
    tolerance = 1e-12
    copies = _search_moves(w, origin, holds, count, load, extra_capacity, budget, penalty, tolerance)
    gain = initial_peak - float(load.max())
    if gain <= tolerance or gain < min_gain * initial_peak:
        return previous, 0
    return _materialize_layer_layout(previous, holds, origin, epr), copies


def _validate_cost_aware_inputs(
    weight: torch.Tensor,
    num_ranks: int,
    experts_per_rank: int,
    redundant_per_rank: int,
    prev_phy2log: Optional[torch.Tensor],
    layers: Optional[Sequence[int]],
    max_copy_slots: Optional[int],
    migration_penalty: float,
    min_gain: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Sequence[int]]:
    """Validate inputs for plan_cost_aware_redundant and return normalized tensors."""
    if num_ranks <= 0 or experts_per_rank <= 0 or redundant_per_rank < 0:
        raise ValueError("invalid rank or slot capacity")
    num_experts = num_ranks * experts_per_rank
    if weight.ndim != 2 or weight.shape[0] == 0 or weight.shape[1] != num_experts:
        raise ValueError("weight must have shape [nonempty layers, ranks * experts_per_rank]")
    if not np.isfinite(min_gain) or not 0 <= min_gain <= 1:
        raise ValueError("min_gain must be between zero and one")
    if not np.isfinite(migration_penalty) or migration_penalty < 0:
        raise ValueError("migration_penalty must be finite and non-negative")
    if max_copy_slots is not None and (not isinstance(max_copy_slots, int) or max_copy_slots < 0):
        raise ValueError("max_copy_slots must be a non-negative integer")

    weight = weight.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(weight).all() or (weight < 0).any():
        raise ValueError("expert load must be finite and non-negative")

    num_layers = weight.shape[0]
    base = static_phy2log(num_layers, num_ranks, experts_per_rank, redundant_per_rank)
    spr = experts_per_rank + redundant_per_rank
    previous = base if prev_phy2log is None else prev_phy2log
    if previous.shape != base.shape or previous.dtype != torch.int64 or previous.device.type != "cpu":
        raise ValueError("previous layout must be a CPU int64 tensor of the expected shape")

    rows = previous.reshape(num_layers, num_ranks, spr)
    if not torch.equal(rows[..., :experts_per_rank], base.view_as(rows)[..., :experts_per_rank]):
        raise ValueError("previous layout violates Pinned-Base")
    if (rows < -1).any() or (rows >= num_experts).any():
        raise ValueError("previous layout contains an invalid expert id")
    ordered = rows.sort(dim=-1).values
    if ((ordered[..., 1:] == ordered[..., :-1]) & (ordered[..., 1:] >= 0)).any():
        raise ValueError("previous layout has duplicate experts on a rank")

    selected = range(num_layers) if layers is None else tuple(layers)
    if len(set(selected)) != len(selected) or any(not 0 <= layer < num_layers for layer in selected):
        raise ValueError("layers must be unique valid indices")
    return weight, base, previous, selected


def plan_cost_aware_redundant(
    weight: torch.Tensor,
    num_ranks: int = 8,
    experts_per_rank: int = 32,
    redundant_per_rank: int = 4,
    prev_phy2log: Optional[torch.Tensor] = None,
    layers: Optional[Sequence[int]] = None,
    *,
    max_copy_slots: Optional[int] = None,
    migration_penalty: float = 0.002,
    min_gain: float = 0.005,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[CopyTask]]:
    """Optimize redundant placement around the current Pinned-Base layout.

    The search scores improvements in peak/mean rank load minus a penalty for
    each newly written slot. ``min_gain`` is the minimum fractional reduction
    of the old peak for accepting a layer. The copy budget is global across the
    selected layers, visited in the caller's order. Emptying a slot costs no
    copy. Existing replicas retain their slot whenever their rank retains them.
    """
    weight, base, previous, selected = _validate_cost_aware_inputs(
        weight, num_ranks, experts_per_rank, redundant_per_rank,
        prev_phy2log, layers, max_copy_slots, migration_penalty, min_gain,
    )
    num_layers, num_experts = weight.shape
    spr = experts_per_rank + redundant_per_rank
    rows = previous.reshape(num_layers, num_ranks, spr)
    budget = len(selected) * num_ranks * redundant_per_rank
    if max_copy_slots is not None:
        budget = min(budget, max_copy_slots)

    result = rows.clone(memory_format=torch.contiguous_format)
    weights, prior, output = weight.numpy(), rows.numpy(), result.numpy()
    for layer in selected:
        target, copies = _search_redundant_layer(
            weights[layer], prior[layer], experts_per_rank,
            budget, migration_penalty, min_gain,
        )
        output[layer] = target
        budget -= copies

    layout = result.view_as(base)
    tasks = _diff_tasks(layout, previous.contiguous(), num_ranks, experts_per_rank, redundant_per_rank)
    return (*log2phy_from_phy2log(layout, num_experts), tasks)
