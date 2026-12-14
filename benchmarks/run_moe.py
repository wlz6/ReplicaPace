"""Distributed SwiGLU MoE benchmark with variable-size dispatch and combine."""

import argparse
from contextlib import ExitStack, nullcontext
from datetime import timedelta
import json
from pathlib import Path
import os
from statistics import fmean
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn.functional import silu

from ReplicaPace.moe_layer import indexed_swiglu
from ReplicaPace.planner import SEARCH_BACKEND, log2phy_from_phy2log

from .placement import (
    LIVE_ABLATIONS, POLICIES, PlacementPolicy, add_planning_arguments, live_slots_changed,
    validate_planning,
)
from .workloads import (
    add_traffic_arguments, count_experts, percentiles, recovery, shifts, traffic,
    validate_traffic,
)


LIVE_POLICIES = ("live", "live-legacy", "live-fixed-schedule", "live-fixed-detection", *LIVE_ABLATIONS)


def tensor_indices(values, device):
    return torch.tensor(values, device=device, dtype=torch.long)


def weight_for(layer, expert, args, dtype):
    generator = torch.Generator().manual_seed(args.weight_seed + layer * args.experts + expert)
    return (torch.randn((3, args.intermediate, args.hidden), generator=generator)
            / args.hidden ** 0.5).to(dtype=dtype)


def swiglu(x, w):
    vectors = x.unsqueeze(-1)
    gated = silu(torch.bmm(w[:, 0], vectors)) * torch.bmm(w[:, 1], vectors)
    return torch.bmm(w[:, 2].transpose(1, 2), gated).squeeze(-1)


def replica_slots(experts, table, counts, rank, step):
    order = experts.argsort(stable=True)
    totals = torch.bincount(experts, minlength=table.shape[0])
    offsets = totals.cumsum(0) - totals
    ordinal = torch.empty_like(order)
    ordinal[order] = torch.arange(order.numel()) - offsets[experts[order]]
    columns = (ordinal + rank + step) % counts[experts]
    return table[experts, columns].long()


def distributed_layer(x, pool, slots, world):
    """Send activations and slot IDs, execute local experts, return token order."""
    ranks, local_slots = slots.div(pool.shape[0], rounding_mode="floor"), slots % pool.shape[0]
    order = ranks.argsort(stable=True)
    send_cpu = torch.bincount(ranks, minlength=world)
    send_sizes = send_cpu.tolist()
    outgoing = send_cpu.to(x.device)
    incoming = torch.empty_like(outgoing)
    dist.all_to_all_single(incoming, outgoing)
    recv_sizes = incoming.tolist()
    incoming_tokens = sum(recv_sizes)

    order = order.to(x.device)
    send_ids = local_slots.to(x.device)[order]
    recv_ids = send_ids.new_empty(incoming_tokens)
    recv_x = x.new_empty((incoming_tokens, x.shape[1]))
    dist.all_to_all_single(recv_ids, send_ids, recv_sizes, send_sizes)
    dist.all_to_all_single(recv_x, x[order], recv_sizes, send_sizes)

    local_y = indexed_swiglu(recv_x, pool, recv_ids)
    received = torch.empty_like(x)
    dist.all_to_all_single(received, local_y, send_sizes, recv_sizes)
    result = torch.empty_like(received)
    result[order] = received
    return result, incoming_tokens


def copy_weights(pool, tasks, slots, rank, world):
    """Stage the full changed-slot exchange before overwriting any weights."""
    outgoing, incoming = [[] for _ in range(world)], [[] for _ in range(world)]
    for layer, src_rank, src_slot, dst_rank, dst_slot, _ in tasks:
        if src_rank == rank:
            outgoing[dst_rank].append(layer * slots + src_slot)
        if dst_rank == rank:
            incoming[src_rank].append(layer * slots + dst_slot)
    send_ids = tensor_indices([slot for peer in outgoing for slot in peer], pool.device)
    recv_ids = tensor_indices([slot for peer in incoming for slot in peer], pool.device)
    staged_send = pool.index_select(0, send_ids)
    staged_recv = pool.new_empty((recv_ids.numel(), *pool.shape[1:]))
    dist.all_to_all_single(staged_recv, staged_send, list(map(len, incoming)), list(map(len, outgoing)))
    pool.index_copy_(0, recv_ids, staged_recv)
    local = len(incoming[rank])
    return recv_ids.numel(), recv_ids.numel() - local


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.current_stream(device).synchronize()


def verify_step(tensors, logical, args, dtype):
    for layer, (x, y) in enumerate(zip(tensors, tensors[1:])):
        unique, inverse = logical[layer].unique(return_inverse=True)
        weights = torch.stack([weight_for(layer, expert, args, dtype) for expert in unique.tolist()])
        expected = swiglu(x.cpu(), weights[inverse])
        if dtype == torch.float32:
            torch.testing.assert_close(y.cpu(), expected, rtol=2e-4, atol=2e-5)
        else:
            torch.testing.assert_close(y.cpu(), expected, rtol=3e-2, atol=2e-3)


def live_runtime(args, policy, pool, tables, rank, world, group, resources):
    from ReplicaPace.controller import ReplicaPaceController, rank_local_tables
    from ReplicaPace.p2p import P2PSwapper

    routes = torch.empty((args.layers, args.experts, 1), dtype=torch.int32)
    counts = torch.empty((args.layers, args.experts), dtype=torch.int32)
    rank_local_tables(tables, rank, policy.slots, routes, counts)
    shard = SimpleNamespace(log2phy=routes.to(pool.device), logcnt=counts.to(pool.device))
    swapper = P2PSwapper(pool, rank, world, group=group)
    resources.callback(swapper.close)
    swapper.exchange_handles()
    legacy = policy.name == "live-legacy"
    # Let the controller create a dedicated Gloo group. Its background
    # all-gather must never race a verification barrier on the benchmark group.
    return resources.enter_context(ReplicaPaceController(
        swapper, shard, num_layers=args.layers, num_ranks=world, experts_per_rank=policy.epr,
        redundant_per_rank=args.redundant, threshold=args.threshold, ema_decay=args.ema_decay,
        warmup_steps=args.warmup_steps, layers_per_step=args.layers_per_step,
        cooldown_steps=args.cooldown, check_every=args.check_every, timeout_s=args.timeout,
        planner="legacy" if legacy else "cost-aware",
        max_copy_slots=None if legacy else policy.copy_budget, min_gain=args.min_gain,
        migration_penalty=args.migration_penalty,
        adaptive_schedule=not legacy and policy.name != "live-fixed-schedule",
        adaptive_detection=not legacy and policy.name != "live-fixed-detection",
        fast_ema_decay=min(0.6, args.ema_decay),
        **LIVE_ABLATIONS.get(policy.name, {}),
    ))


def _build_weight_pool(args, policy, rank, device, dtype):
    """Allocate the per-rank expert slot pool and populate base expert weights."""
    slots = policy.slots
    pool = torch.zeros(
        (args.layers * slots, 3, args.intermediate, args.hidden),
        dtype=dtype,
        device=device,
    )
    for layer in range(args.layers):
        for slot in range(policy.epr):
            pool[layer * slots + slot].copy_(
                weight_for(layer, rank * policy.epr + slot, args, dtype)
            )
    return pool


def _run_warmup(args, pattern, seed, rank, world, device, dtype, view, tables, counts):
    """Run untimed MoE forwards before measurement when warmup is enabled."""
    if not args.warmup:
        return
    logical = next(traffic(args, world, pattern, seed))[:, rank]
    warmup_x = torch.zeros((args.tokens, args.hidden), dtype=dtype, device=device)
    for warmup_step in range(args.warmup):
        x = warmup_x
        for layer in range(args.layers):
            destination = replica_slots(logical[layer], tables[layer], counts[layer], rank, warmup_step)
            x, _ = distributed_layer(x, view[layer], destination, world)


def _forward_step(x, logical, view, tables, counts, rank, world, step, verify):
    """Execute one multi-layer MoE step, optionally recording activations for verification."""
    tensors = [x] if verify else None
    layer_tokens = []
    for layer in range(view.shape[0]):
        destination = replica_slots(logical[layer], tables[layer], counts[layer], rank, step)
        x, received = distributed_layer(x, view[layer], destination, world)
        layer_tokens.append(received)
        if verify:
            tensors.append(x)
    return layer_tokens, tensors


def _observe_live_step(
    controller, policy, local_counts, experts, slot_bytes,
    step, step_ms, pending_copy_slots, tables, counts,
):
    """Advance the async live controller and extract step planning/migration metrics."""
    old_version, old_plans = controller.layout_version, controller.plans
    old_plan_time = controller.planner_ms
    old_event, old_submitted = controller.event, controller.migration_slots
    old_copy_time = controller.migration_ms

    action = controller.on_step(local_counts, tpot_ms=step_ms)
    if action == "disabled":
        raise RuntimeError(f"live migration failed at step {step}") from controller.failure

    plan_ms = controller.planner_ms - old_plan_time if controller.plans > old_plans else None
    changed = controller.layout_version != old_version
    if controller.routing_phy2log is not policy.layout:
        policy.layout = controller.routing_phy2log
        _, tables, counts = log2phy_from_phy2log(policy.layout, experts)

    copies, remote, copy_ms = 0, 0, None
    if controller.event is not old_event:
        if old_event is not None:
            copies = remote = pending_copy_slots
            copy_ms = controller.migration_ms - old_copy_time
        pending_copy_slots = controller.migration_slots - old_submitted

    live_data = {
        "action": action,
        "snapshot_version": controller.snapshot_version,
        "layout_version": controller.layout_version,
        "plan_id": controller.last_plan_id,
        "submitted_bytes": controller.migration_slots * slot_bytes,
        "paused_steps": controller.feedback.paused_steps if controller.feedback is not None else 0,
    }
    return plan_ms, copy_ms, copies, remote, changed, pending_copy_slots, tables, counts, live_data


def _apply_sync_placement(result, policy, pool, experts, rank, world, device, push, tables, counts):
    """Exchange changed weights synchronously and refresh local routing tables."""
    plan_ms = result.planner_ms
    changed = not torch.equal(policy.layout, result.layout)
    copies, remote, copy_ms = 0, 0, None
    if result.tasks:
        synchronize(device)
        before_copy = time.perf_counter_ns()
        with push("weight_exchange_and_commit"):
            copies, remote = copy_weights(pool, result.tasks, policy.slots, rank, world)
            synchronize(device)
        copy_ms = (time.perf_counter_ns() - before_copy) / 1e6
    if changed:
        policy.layout = result.layout
        _, tables, counts = log2phy_from_phy2log(policy.layout, experts)
    return plan_ms, copy_ms, copies, remote, changed, tables, counts


def trial(args, pattern, seed, name, rank, world, device, stats_group, resources):
    """Run one distributed MoE benchmark trial for a given traffic pattern, seed, and policy."""
    policy = PlacementPolicy(args, world, name)
    slots = policy.slots
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    pool = _build_weight_pool(args, policy, rank, device, dtype)
    view = pool.view(args.layers, slots, *pool.shape[1:])
    slot_bytes = pool[0].numel() * pool.element_size()
    _, tables, counts = log2phy_from_phy2log(policy.layout, args.experts)

    controller = None
    if name in LIVE_POLICIES:
        controller = live_runtime(args, policy, pool, tables, rank, world, stats_group, resources)
    generator = torch.Generator().manual_seed(seed * world + rank)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    _run_warmup(args, pattern, seed, rank, world, device, dtype, view, tables, counts)
    synchronize(device)
    dist.barrier(group=stats_group)

    rows = []
    step_ms = None
    pending_copy_slots = 0
    push = torch.cuda.nvtx.range if device.type == "cuda" else lambda _: nullcontext()
    for step, routes in enumerate(traffic(args, world, pattern, seed)):
        logical = routes[:, rank]
        x = torch.randn((args.tokens, args.hidden), generator=generator, dtype=dtype).to(device)
        verify = args.verify_every > 0 and (step % args.verify_every == 0 or step == args.steps - 1)
        synchronize(device)
        start = time.perf_counter_ns()

        with push("dispatch_compute_combine"):
            layer_tokens, tensors = _forward_step(
                x, logical, view, tables, counts, rank, world, step, verify
            )

        plan_ms, copy_ms, copies, remote = None, None, 0, 0
        changed, result, live_data = False, None, {}
        previous_layout = controller.phy2log if controller is not None else None
        with push("statistics_and_plan"):
            local_counts = count_experts(logical, args.experts)
            if controller is None:
                dist.all_reduce(local_counts, group=stats_group)
                result = policy.observe(local_counts, step)
            else:
                (
                    plan_ms, copy_ms, copies, remote, changed,
                    pending_copy_slots, tables, counts, live_data,
                ) = _observe_live_step(
                    controller, policy, local_counts, args.experts, slot_bytes,
                    step, step_ms, pending_copy_slots, tables, counts,
                )
        if controller is None and result is not None:
            plan_ms, copy_ms, copies, remote, changed, tables, counts = _apply_sync_placement(
                result, policy, pool, args.experts, rank, world, device, push, tables, counts
            )

        synchronize(device)
        step_ms = (time.perf_counter_ns() - start) / 1e6
        if controller is not None and changed:
            live_data["activated_slots"] = live_slots_changed(previous_layout, controller.phy2log)
        if verify:
            verify_step(tensors, logical, args, dtype)
            if result is not None:
                for layer, _, _, dst_rank, dst_slot, expert in result.tasks:
                    if dst_rank == rank:
                        assert torch.equal(
                            view[layer, dst_slot].cpu(), weight_for(layer, expert, args, dtype)
                        )
            dist.barrier(group=stats_group)

        rows.append({
            "step": step,
            "step_ms": step_ms,
            "tokens_by_layer": layer_tokens,
            "planner_ms": plan_ms,
            "copy_ms": copy_ms,
            "layout_changed": changed,
            "copy_bytes": copies * slot_bytes,
            "remote_bytes": remote * slot_bytes,
            "verified": verify,
            **live_data,
        })
    return {
        "rank": rank, "rows": rows, "slot_bytes": slot_bytes,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }


def summarize(args, pattern, gathered):
    steps, plans, copy_ms, ratios = [], [], [], []
    moved, remote = 0, 0
    world = len(gathered)
    for rank_rows in zip(*(rank["rows"] for rank in gathered), strict=True):
        assert all(row["layout_changed"] == rank_rows[0]["layout_changed"] for row in rank_rows)
        steps.append(max(r["step_ms"] for r in rank_rows))
        load = torch.tensor([row["tokens_by_layer"] for row in rank_rows])
        assert (load.sum(0) == world * args.tokens).all()
        ratios.append((load.max(0).values.float() / args.tokens).mean().item())
        step_plans = [r["planner_ms"] for r in rank_rows if r["planner_ms"] is not None]
        step_copies = [r["copy_ms"] for r in rank_rows if r["copy_ms"] is not None]
        if step_plans:
            plans.append(max(step_plans))
        if step_copies:
            copy_ms.append(max(step_copies))
        moved += sum(r["copy_bytes"] for r in rank_rows)
        remote += sum(r["remote_bytes"] for r in rank_rows)
    memory = [r["peak_allocated_bytes"] for r in gathered if r["peak_allocated_bytes"] is not None]
    async_copy = "action" in gathered[0]["rows"][0]
    per_rank_ipc = None
    activation_steps, activation_ms, first_steps, first_ms = [], [], [], []
    starts = {}
    first_plans = set()
    elapsed = 0.0
    for step, (row, duration) in enumerate(zip(gathered[0]["rows"], steps, strict=True)):
        elapsed += duration
        if async_copy and row["planner_ms"] is not None:
            starts[row["plan_id"]] = (step, elapsed)
        if slots := row.get("activated_slots", 0):
            start, accepted_at = starts[row["plan_id"]]
            lag, duration_ms = step - start, elapsed - accepted_at
            if row["plan_id"] not in first_plans:
                first_plans.add(row["plan_id"])
                first_steps.append(lag)
                first_ms.append(duration_ms)
            activation_steps.extend([lag] * slots)
            activation_ms.extend([duration_ms] * slots)
    if async_copy:
        per_rank_ipc = []
        for rank in gathered:
            elapsed_ms = sum(row["copy_ms"] or 0.0 for row in rank["rows"])
            size = sum(row["remote_bytes"] for row in rank["rows"])
            per_rank_ipc.append(size / (elapsed_ms * 1e6) if elapsed_ms > 0 else None)
    return {
        "step_ms": percentiles(steps), "planner_ms": percentiles(plans),
        "weight_copy_ms": percentiles(copy_ms), "copy_bytes": moved, "remote_bytes": remote,
        "weight_copy_timing": "cuda_event_per_rank" if async_copy else "staged_collective_wall_time",
        "aggregate_remote_copy_gb_s": (remote / (sum(copy_ms) * 1e6)
                                       if not async_copy and sum(copy_ms) else None),
        "ipc_copy_gb_s_by_rank": per_rank_ipc,
        "mean_max_over_mean": fmean(ratios), "max_over_mean_by_step": ratios,
        "final_quarter_max_over_mean": fmean(ratios[-max(1, len(ratios) // 4):]),
        "recovery": recovery(ratios, shifts(args, pattern), args.recovery_target, args.recovery_window),
        "tokens_per_second": world * args.tokens * len(steps) * 1000 / sum(steps),
        "first_activation_steps": percentiles(first_steps), "first_activation_ms": percentiles(first_ms),
        "activation_steps": percentiles(activation_steps), "activation_ms": percentiles(activation_ms),
        "activated_slots": len(activation_steps),
        "submitted_copy_bytes": sum(rank["rows"][-1].get("submitted_bytes", 0) for rank in gathered)
                                if async_copy else moved,
        "rank_paused_steps": sum(rank["rows"][-1].get("paused_steps", 0) for rank in gathered),
        "max_rank_peak_allocated_bytes": max(memory) if memory else None,
        "graph_recaptures": None,
        "verified_steps": sum(row["verified"] for row in gathered[0]["rows"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_traffic_arguments(parser)
    add_planning_arguments(parser)
    parser.add_argument("--backend", choices=("gloo", "nccl"), default="nccl")
    parser.add_argument("--policies", choices=POLICIES + LIVE_POLICIES, nargs="+",
                        default=["legacy", "deepseek", "cost"])
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--intermediate", type=int, default=256)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--memory-budget-mib", type=int, help="per-GPU PyTorch allocation cap")
    parser.add_argument("--weight-seed", type=int, default=301)
    parser.add_argument("--warmup", type=int, default=4, help="untimed MoE forwards")
    parser.add_argument("--layers-per-step", type=int, default=4, help="live fixed scheduling cap")
    parser.add_argument("--verify-every", type=int, default=32, help="0 disables reference checks")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads per rank")
    parser.add_argument("--out", default="results/distributed_moe.json")
    args = parser.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    validate_traffic(args, world)
    validate_planning(args)
    if min(args.hidden, args.intermediate, args.threads, args.timeout, args.layers_per_step) < 1:
        parser.error("hidden size, intermediate size, thread count and timeout must be positive")
    if min(args.verify_every, args.warmup) < 0:
        parser.error("verification frequency and warm-up cannot be negative")
    if args.backend != "nccl" and any(name in LIVE_POLICIES for name in args.policies):
        parser.error("live policies require NCCL and CUDA IPC")
    if args.memory_budget_mib is not None and (
            args.memory_budget_mib <= 0 or args.backend != "nccl"):
        parser.error("the memory budget must be positive and used with NCCL")
    torch.set_num_threads(args.threads)
    if args.backend == "nccl":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        if args.memory_budget_mib is not None:
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(
                min(1.0, args.memory_budget_mib * 2**20 / total), device)
    else:
        device = torch.device("cpu")
    timeout = timedelta(seconds=args.timeout)
    dist.init_process_group(args.backend, timeout=timeout)
    stats_group = dist.new_group(backend="gloo", timeout=timeout) if args.backend == "nccl" else None
    results = []
    try:
        for pattern in args.patterns:
            for seed in args.seeds:
                for name in args.policies:
                    with ExitStack() as resources:
                        data = trial(args, pattern, seed, name, rank, world, device, stats_group, resources)
                    gathered = [None] * world
                    dist.all_gather_object(gathered, data, group=stats_group)
                    if rank == 0:
                        results.append({"pattern": pattern, "seed": seed, "policy": name,
                                        "ranks": gathered, "summary": summarize(args, pattern, gathered)})
                        print(f"EP={world} {pattern} seed={seed} {name} complete", flush=True)
    finally:
        if stats_group is not None:
            dist.destroy_process_group(stats_group)
        dist.destroy_process_group()
    if rank == 0:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "benchmark": "distributed_eager_moe", "config": vars(args), "ep_size": world,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "cost_search": SEARCH_BACKEND, "runs": results,
        }, indent=2) + "\n")
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
