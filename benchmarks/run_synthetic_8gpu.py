"""TPOT under a traffic shift across a full stack of MoE layers.

torchrun --nproc_per_node=8 benchmarks/run_synthetic_8gpu.py

  static       - no balancing at all
  stw          - our planner, copy synchronously, re-capture the graph
  stw_inplace  - our planner, copy synchronously, commit the table in place
  stw_official - DeepSeek's official EPLB planner + staged full reshuffle
                 (barriers + a pool-sized buffer to break copy cycles) + re-capture
  stw_official_inplace
               - same planner and staged copy, but in-place commit, no re-capture
  live         - our planner, stage in background, commit the table in place
"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.distributed as dist

from ReplicaPace.controller import ReplicaPaceController, rank_local_tables
from ReplicaPace.eplb_official import rebalance_experts
from ReplicaPace.moe_layer import MoEStack
from ReplicaPace.p2p import P2PSwapper
from ReplicaPace.planner import (log2phy_from_phy2log, plan_incremental_redundant,
                                 rank_load, static_phy2log)
from benchmarks.placement import LIVE_ABLATIONS, full_layout_copies

EXPERTS, RANKS, EPR, RED = 256, 8, 32, 4
SLOTS = EPR + RED
MOE_INTER = 512
LIVE_POLICIES = ("live", "live-legacy", *LIVE_ABLATIONS)
STW_POLICIES = ("stw", "stw_inplace", "stw_official", "stw_official_inplace")


def zipf_probs(experts, alpha, shift):
    """-> probs [experts], Zipf(alpha) over a hot set rotated by `shift`.

    The permutation is seeded, not drawn per step: a hot set that moves every
    step makes every expert equally hot on average, and then no placement can
    beat the static one.
    """
    p = 1.0 / torch.arange(1, experts + 1, dtype=torch.float32) ** alpha
    perm = torch.randperm(experts, generator=torch.Generator().manual_seed(0))
    probs = torch.zeros(experts)
    probs[(perm + shift) % experts] = p / p.sum()
    return probs


def phase_probs(layers, alpha, shift):
    """-> probs [L, E]; layer l's hot set is rotated a further 8 experts.

    Layers that shared a hot set would all get the same plan, and then 40 layers
    would only be the single-layer experiment repeated.
    """
    return torch.stack([zipf_probs(EXPERTS, alpha, shift + 8 * l)
                        for l in range(layers)])


def official_walk(stack, sw, copies, rank):
    """Full reshuffle with one scratch slot per cycle.

    Task = "dst gid gets the OLD content of src gid", gid global pool id. Run:
    a task is runnable when no pending task pulls its dst as source; run the
    runnable set, barrier, repeat. On a pure cycle, the owner of the smallest
    dst immediately pulls its OLD src into one scratch slot (its content is
    then safe), pops the task, and dst<-scratch is deferred to the very end.
    Deterministic: all ranks compute the same global map and break cycles in
    the same order, so rounds stay in lockstep without a coordinator.
    """
    POOL = len(stack.w_pool)
    pending = {
        t.dst_rank * POOL + t.layer * SLOTS + t.dst_slot:
        (t.src_rank, t.src_rank * POOL + t.layer * SLOTS + t.src_slot)
        for t in copies
    }
    deferred = []
    s = sw.stream
    while pending:
        consumed = {t[1] for t in pending.values()} & set(pending)
        ready = {d: t for d, t in pending.items() if d not in consumed}
        if not ready:
            d = min(pending)        # deterministic cycle pick
            sr, sp = pending[d]
            if d // POOL == rank:
                scratch = torch.empty_like(stack.w_pool[:1])
                sw.pull_into(scratch, 0, sr, sp % POOL, stream=s)
                deferred.append((d % POOL, scratch))
            s.synchronize()
            dist.barrier()
            pending.pop(d)
            continue
        for dst, (peer, src) in ready.items():
            if dst // POOL == rank:
                sw.pull_into(stack.w_pool, dst % POOL, peer, src % POOL, stream=s)
            pending.pop(dst)
        s.synchronize()
        dist.barrier()
    for dst, scratch in deferred:
        stack.w_pool[dst].copy_(scratch[0])
    torch.cuda.synchronize()
    dist.barrier()


def stage_reshuffle(stack, sw, copies, rank, staging):
    """Finish every rank's reads before overwriting any source slot."""
    local = [task for task in copies if task.dst_rank == rank]
    dist.barrier()
    for i, task in enumerate(local):
        sw.pull_into(staging, i, task.src_rank, task.layer * SLOTS + task.src_slot)
    sw.stream.synchronize()
    dist.barrier()
    for i, task in enumerate(local):
        stack.w_pool[task.layer * SLOTS + task.dst_slot].copy_(staging[i])
    torch.cuda.synchronize()


def build(rank, layers, hidden, replicas):
    """-> a MoEStack whose every layer holds experts [rank*EPR, (rank+1)*EPR)
    in its base slots, each slot tagged with its (layer, expert).

    Weights are drawn on the device: 40 layers of base experts is ~8 GB, which
    a host generator would spend minutes on.
    """
    stack = MoEStack(layers, EXPERTS, SLOTS, hidden, MOE_INTER, max_replicas=replicas)
    l2p = torch.full((layers, EXPERTS, replicas), -1, dtype=torch.int32)
    cnt = torch.zeros(layers, EXPERTS, dtype=torch.int32)
    mine = torch.arange(rank * EPR, (rank + 1) * EPR)
    l2p[:, mine, 0] = torch.arange(EPR, dtype=torch.int32)
    cnt[:, mine] = 1
    stack.load_routing(l2p.cuda(), cnt.cuda())

    g = torch.Generator(device="cuda").manual_seed(rank)
    for l in range(layers):
        lo = l * SLOTS
        stack.w_pool[lo:lo + EPR].copy_(
            torch.randn(EPR, 3, MOE_INTER, hidden, generator=g, device="cuda",
                        dtype=torch.bfloat16) * 0.02)
        # (layer, expert) tag, read back by verify_replicas; both fit exactly in
        # bf16, which is integer-exact up to 256
        stack.w_pool[lo:lo + EPR, 0, 0, 0] = l
        stack.w_pool[lo:lo + EPR, 0, 0, 1] = mine.to("cuda", torch.bfloat16)
    return stack


def verify_replicas(stack, layout, rank):
    """-> list of replica slots whose weights are not their own expert's.

    Checks the tag build() planted, so a pull that landed in the right slot of
    the wrong layer -- the way multi-layer breaks if the layer is dropped from a
    copy task -- shows up here rather than as slightly worse output.
    """
    l2p, cnt = stack.log2phy.cpu(), stack.logcnt.cpu()
    # A stale route can still point to a correctly tagged but withdrawn slot.
    _, inverse, _ = log2phy_from_phy2log(layout, EXPERTS)
    expected, counts = rank_local_tables(inverse, rank, SLOTS, torch.empty_like(l2p),
                                         torch.empty_like(cnt))
    torch.testing.assert_close(cnt, counts)
    torch.testing.assert_close(l2p.sort(-1).values, expected.sort(-1).values)
    tag = stack.w_pool[:, 0, 0, :2].float().cpu()
    bad = []
    for l in range(len(layout)):
        for e in range(EXPERTS):
            for s in l2p[l, e, :cnt[l, e]].tolist():
                got = (int(tag[l * SLOTS + s, 0]), int(tag[l * SLOTS + s, 1]))
                if got != (l, e):
                    bad.append((l, e, s, got))
    return bad


def local_tokens(ids, logcnt, size):
    """ids [L, T] -> [L, size] of experts reachable in each layer's own table.

    Fixed length so the captured graph keeps a static input shape; padded by
    repeating, which is what a real engine's bucketed batch does.
    """
    cnt = logcnt.cpu()
    out = torch.empty(ids.shape[0], size, dtype=ids.dtype)
    for l in range(ids.shape[0]):
        reach = ids[l][cnt[l, ids[l]] > 0]
        if reach.numel() == 0:
            reach = (cnt[l] > 0).nonzero()[:1, 0]
        out[l] = reach[torch.arange(size) % reach.numel()]
    return out


def cluster_reduce(tpot, ctrl_ms, imbalance, split, commits, plans, bad,
                   steps, world, rank):
    """Merge per-rank measurements into cluster-view ones, off the clock.
    """
    stream = torch.tensor([tpot, ctrl_ms, imbalance], dtype=torch.float64,
                          device="cuda")
    dist.all_reduce(stream, op=dist.ReduceOp.MAX)

    ntasks = torch.zeros(steps, dtype=torch.int64, device="cuda")
    times = torch.zeros(steps, 4, dtype=torch.float64, device="cuda")
    for st, n, pl, dr, cp, rc in split:
        ntasks[st] = n
        times[st] = torch.tensor([pl, dr, cp, rc])
    dist.all_reduce(ntasks, op=dist.ReduceOp.SUM)
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    merged = [(st, int(ntasks[st]), *times[st].tolist())
              for st in times.any(dim=1).nonzero().flatten().tolist()]

    counts = torch.tensor([commits, plans], dtype=torch.int64, device="cuda")
    dist.all_reduce(counts, op=dist.ReduceOp.MAX)

    width = torch.tensor([len(bad)], dtype=torch.int64, device="cuda")
    dist.all_reduce(width, op=dist.ReduceOp.MAX)
    bad_all = []
    if width.item():
        rows = torch.full((int(width.item()), 6), -1, dtype=torch.int64,
                          device="cuda")
        for i, (l, e, s, (tl, te)) in enumerate(bad):
            rows[i] = torch.tensor([rank, l, e, s, tl, te])
        gathered = [torch.empty_like(rows) for _ in range(world)]
        dist.all_gather(gathered, rows)
        bad_all = [tuple(r) for g in gathered for r in g.tolist() if r[1] >= 0]

    return (stream[0].tolist(), stream[1].tolist(), stream[2].tolist(),
            merged, int(counts[0]), int(counts[1]), bad_all)


def run(policy, args, rank, world, stack, sw):
    """Drive `stack` for args.steps decode steps under `policy`.

    -> dict of per-step tpot [steps] in ms, ctrl_ms [steps] (the policy's own
    CPU time), imbalance [steps], actions [steps], commit counts, and for stw
    the plan / copy / recapture split of each stall.
    """
    torch.cuda.set_device(rank)
    L = args.layers
    gen = torch.Generator().manual_seed(1234)
    ctrl = None
    if policy in LIVE_POLICIES:
        legacy = policy == "live-legacy"
        ctrl = ReplicaPaceController(
            sw, stack, num_layers=L, num_ranks=RANKS, experts_per_rank=EPR,
            redundant_per_rank=RED, threshold=args.threshold, warmup_steps=args.warmup,
            layers_per_step=args.layers_per_step, cooldown_steps=args.cooldown,
            check_every=args.check_every, planner="legacy" if legacy else args.live_planner,
            max_copy_slots=None if legacy else args.live_copy_budget,
            adaptive_detection=not legacy and args.live_adaptive_detection,
            adaptive_schedule=not legacy and args.live_adaptive_schedule,
            **LIVE_ABLATIONS.get(policy, {}),
        )

    layout = static_phy2log(L, RANKS, EPR, RED)
    official = policy.startswith("stw_official")
    walk = os.environ.get("STW_OFF_MODE", "staged") == "walk"
    staging = torch.empty_like(stack.w_pool) if (official or args.init_official) and not walk else None

    def reshuffle(copies):
        if walk:
            official_walk(stack, sw, copies, rank)
        else:
            stage_reshuffle(stack, sw, copies, rank, staging)

    if os.environ.get("ALLOC_BUF"):     # A/B probe for "extra pool allocation slows the replay"
        _buf = torch.empty_like(stack.w_pool)
    ema = torch.zeros(L, EXPERTS)
    tpot, actions, imbalance, ctrl_ms, split = [], [], [], [], []
    stw_last, stw_commits = -args.cooldown, 0
    host_l = torch.full(tuple(stack.log2phy.shape), -1, dtype=torch.int32)
    host_c = torch.zeros(tuple(stack.logcnt.shape), dtype=torch.int32)

    if args.trace:
        td = torch.load(args.trace, map_location="cpu", weights_only=True)
        phase = [td["phases"][k]["counts"][:L].float() + 1e-6
                 for k in ("phaseA_code", "phaseB_math_wiki")]
        if any(weights.shape != (L, EXPERTS) for weights in phase):
            raise ValueError(f"trace must cover {L} layers and exactly {EXPERTS} experts")
    else:
        phase = [phase_probs(L, args.alpha, 0),
                 phase_probs(L, args.alpha, args.drift)]
    # counts are generated on the host here; stage them pinned, as a .cuda() on
    # pageable memory would block until the stream drains and charge the whole
    # decode step to the controller
    pin = torch.empty(L, EXPERTS).pin_memory()
    dev_counts = torch.empty(L, EXPERTS, device="cuda")
    x = torch.randn(args.tokens, args.hidden, device="cuda", dtype=torch.bfloat16)
    if args.init_official:
        # layout-level A/B: install the official placement BEFORE the first
        # capture, no commits afterwards -- isolates "layout itself" from any
        # re-capture or staging effects
        phy0, l2p0, _ = rebalance_experts(torch.ones(L, EXPERTS), RANKS * SLOTS, 1, 1, RANKS)
        reshuffle(full_layout_copies(layout, phy0, SLOTS))
        layout = phy0
        l0, cn0 = rank_local_tables(l2p0, rank, SLOTS, host_l, host_c)
        stack.load_routing(l0.cuda(), cn0.cuda())
    ids0 = torch.multinomial(phase[0], args.tokens, replacement=True, generator=gen)
    stack.capture(x, local_tokens(ids0, stack.logcnt, args.tokens).cuda().to(torch.int32))
    initial_captures = stack.captures
    # exercise the planner once off the clock: first call pays numpy/BLAS import
    # and allocator warmup, which would otherwise land on whichever step plans
    plan_incremental_redundant(torch.ones(L, EXPERTS), RANKS, EPR, RED)
    for _ in range(3):
        stack.replay()
    torch.cuda.synchronize()

    for step in range(args.steps):
        ids = torch.multinomial(phase[0 if step < args.shift_at else 1],
                                args.tokens, replacement=True, generator=gen)
        counts = torch.zeros(L, EXPERTS).scatter_add_(
            1, ids, torch.ones(L, args.tokens))
        ema.mul_(0.9).add_(counts, alpha=0.1)
        stack.static_expert.copy_(
            local_tokens(ids, stack.logcnt, args.tokens).to(torch.int32))
        pin.copy_(counts)
        dev_counts.copy_(pin, non_blocking=True)

        # Capture the exact layout that serves this replay. on_step may
        # withdraw or publish routes for the following step.
        served = ctrl.routing_phy2log if ctrl is not None else layout
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        stack.replay()

        act, t1 = "-", time.perf_counter()
        if ctrl is not None:
            act = ctrl.on_step(dev_counts, tpot_ms=tpot[-1] if tpot else None)
            if act == "disabled":
                raise RuntimeError("live rebalancing was disabled") from ctrl.failure
        elif policy in STW_POLICIES and step >= args.warmup and step - stw_last >= args.cooldown:
            stats = ema * world
            load = rank_load(layout, stats, RANKS)
            per_layer = load.max(-1).values / load.mean(-1)
            hot = (per_layer > args.threshold).nonzero().flatten().tolist()
            if hot:
                a = time.perf_counter()
                if official:
                    target, inverse, _ = rebalance_experts(stats, RANKS * SLOTS, 1, 1, RANKS)
                    tasks = full_layout_copies(layout, target, SLOTS)
                else:
                    target, inverse, _, tasks = plan_incremental_redundant(
                        stats, RANKS, EPR, RED, prev_phy2log=layout, layers=hot)
                stw_last = step
                # A rank may lose a replica without receiving any copies.
                # All ranks publish whenever the global layout changes.
                if not torch.equal(target, layout):
                    b = time.perf_counter()
                    torch.cuda.synchronize()
                    c = time.perf_counter()
                    if official:
                        reshuffle(tasks)
                    else:
                        mine = sw.local_tasks(tasks, SLOTS)
                        if mine:
                            sw.pull_batch(mine).synchronize()
                    d = time.perf_counter()
                    routes, counts_local = rank_local_tables(inverse, rank, SLOTS, host_l, host_c)
                    if policy.endswith("_inplace"):
                        sw.commit(stack.log2phy, routes.cuda(), stack.logcnt, counts_local.cuda())
                        act = "commit"
                    else:
                        stack.load_routing(routes.cuda(), counts_local.cuda())
                        stack.capture(stack.static_x, stack.static_expert, warmup=0)
                        act = "recapture"
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - d
                    writes = sum(task.dst_rank == rank for task in tasks)
                    split.append((step, writes, (b - a) * 1e3, (c - b) * 1e3,
                                  (d - c) * 1e3, elapsed * 1e3))
                    stw_commits += 1
                    layout = target
        t2 = time.perf_counter()
        torch.cuda.synchronize()
        tpot.append((time.perf_counter() - t0) * 1e3)
        ctrl_ms.append((t2 - t1) * 1e3)
        actions.append(act)

        # every rank sees the same traffic mix here, so the local EMA stands in
        # for the global load; only the layout in force differs per policy
        load = rank_load(served, ema * world, RANKS)
        imbalance.append((load.max(-1).values / load.mean(-1).clamp(min=1e-9)).mean().item())

    bad = verify_replicas(stack, ctrl.routing_phy2log if ctrl is not None else layout, rank)
    rank_metrics = dict(rank=rank, graph_recaptures=stack.captures - initial_captures,
                        device=torch.cuda.get_device_name(), free_bytes=torch.cuda.mem_get_info()[0],
                        peak_allocated_bytes=torch.cuda.max_memory_allocated())
    if ctrl is not None:
        rank_metrics.update(submitted_bytes=ctrl.migration_slots * sw.slot_bytes,
                            completed_bytes=ctrl.migration_completed_slots * sw.slot_bytes,
                            p2p_ms=ctrl.migration_ms, planner_ms=ctrl.planner_ms)
        ctrl.close()
    per_rank = [None] * world
    dist.all_gather_object(per_rank, rank_metrics)
    tpot, ctrl_ms, imbalance, split, commits, plans, bad = cluster_reduce(
        tpot, ctrl_ms, imbalance, split,
        ctrl.commits if ctrl else stw_commits,
        0 if ctrl is None else ctrl.plans, bad, args.steps, world, rank)
    return dict(policy=policy, tpot=tpot, actions=actions, imbalance=imbalance,
                ctrl_ms=ctrl_ms, commits=commits, plans=plans, split=split,
                bad=bad, per_rank=per_rank)


def stats(v):
    """v [steps] of per-step times -> dict of p50 / p99 / worst / mean."""
    t = torch.tensor(v)
    return dict(p50=t.median().item(), p95=t.quantile(0.95).item(),
                p99=t.quantile(0.99).item(),
                worst=t.max().item(), mean=t.mean().item())


def main():
    global RANKS, EXPERTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--shift-at", type=int, default=80)
    # the forward gathers [tokens, 3, moe_inter, hidden] per layer, so tokens
    # sets both the step cost and the graph's peak memory
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=1.1)
    ap.add_argument("--drift", type=int, default=64)
    ap.add_argument("--threshold", type=float, default=1.35)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--cooldown", type=int, default=20)
    ap.add_argument("--check-every", type=int, default=8)
    ap.add_argument("--layers-per-step", type=int, default=4)
    ap.add_argument("--live-planner", choices=("legacy", "cost-aware"), default="cost-aware")
    ap.add_argument("--live-copy-budget", type=int)
    ap.add_argument("--live-adaptive-detection", action="store_true")
    ap.add_argument("--live-adaptive-schedule", action="store_true")
    ap.add_argument("--policies",
                default="static,stw,stw_inplace,stw_official,stw_official_inplace,live")
    # real Qwen3.6 router decisions from collect_router_trace.py, replacing the
    # synthetic Zipf phases with phaseA_code / phaseB_math_wiki
    ap.add_argument("--trace")
    ap.add_argument("--init-official", action="store_true")
    ap.add_argument("--out", default="results/stage4_timeline.json")
    args = ap.parse_args()
    policies = args.policies.split(",")
    if min(args.layers, args.tokens, args.steps) < 1 or args.hidden < 2:
        ap.error("layers, tokens and steps must be positive and hidden must be at least 2")
    if set(policies) - {"static", *STW_POLICIES, *LIVE_POLICIES}:
        ap.error("unknown policy")
    if args.init_official and any(p != "static" and not p.startswith("stw_official") for p in policies):
        ap.error("Pinned-Base policies cannot start with an official reshuffle")
    if any(LIVE_ABLATIONS.get(p, {}).get("contention_aware") for p in policies) and not args.live_adaptive_schedule:
        ap.error("feedback policies require --live-adaptive-schedule")

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    RANKS, EXPERTS = world, world * EPR
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)

    out = {}
    for policy in policies:
        torch.cuda.reset_peak_memory_stats()
        replicas = 8 if args.init_official or policy.startswith("stw_official") else 1
        stack = build(rank, args.layers, args.hidden, replicas)
        sw = P2PSwapper(stack.w_pool, rank, world)
        sw.exchange_handles()
        dist.barrier()
        out[policy] = run(policy, args, rank, world, stack, sw)
        sw.close()
        del stack, sw
        torch.cuda.empty_cache()
        dist.barrier()

    if rank == 0:
        peak = max(r["peak_allocated_bytes"] for policy in out.values() for r in policy["per_rank"])
        print(f"{args.layers} layers, {args.tokens} tokens/step, {args.steps} steps, "
              f"shift at {args.shift_at}, Zipf(alpha={args.alpha}) rotating "
              f"{args.drift} experts, peak (max over ranks) "
              f"{peak / 2**30:.1f} GiB\n")
        hdr = (f"{'policy':<10}{'TPOT p50':>10}{'p99':>9}{'worst':>9}"
               f"{'Max/Mean last100':>18}{'commits':>9}")
        print(hdr)
        print("-" * len(hdr))
        for p in policies:
            r = out[p]
            s = stats(r["tpot"])
            # a single step's Max/Mean is mostly sampling noise; average the
            # steady state instead
            settled = torch.tensor(r["imbalance"][-100:]).mean().item()
            print(f"{p:<10}{s['p50']:>10.3f}{s['p99']:>9.3f}{s['worst']:>9.3f}"
                  f"{settled:>18.3f}{r['commits']:>9}")

        for p in policies:
            if out[p]["bad"]:
                print(f"\n!! {p}: {len(out[p]['bad'])} replica slots across "
                      f"all ranks hold the wrong weights "
                      f"(rank, layer, expert, slot, got_l, got_e), first "
                      f"{out[p]['bad'][:3]}")
            if out[p]["split"]:
                base = torch.tensor(out["static"]["tpot"]).median().item() \
                    if "static" in out else 0.0
                print(f"\n{p} stalls (ms). drain = waiting out the replay this "
                      f"step launched, which every step pays; plan runs on the "
                      f"CPU beside it and is free whenever drain > 0. slots "
                      f"is the cluster-wide total, each time column is the "
                      f"slowest rank's.")
                print(f"  {'step':>5}{'slots':>7}{'plan':>8}{'drain':>8}"
                      f"{'copy':>8}{'recap':>8}{'TPOT':>8}{'vs p50':>8}")
                for st, n, pl, dr, cp, rc in out[p]["split"]:
                    t = out[p]["tpot"][st]
                    print(f"  {st:>5}{n:>7}{pl:>8.1f}{dr:>8.1f}{cp:>8.1f}"
                          f"{rc:>8.1f}{t:>8.1f}{t - base:>+8.1f}")

        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f)
        print(f"\nsaved {args.out}")

        if "stw" in out and "live" in out:
            worst_stw = stats(out["stw"]["tpot"])["worst"]
            worst_live = stats(out["live"]["tpot"])["worst"]
            print(f"worst single step: stw {worst_stw:.2f} ms vs live "
                  f"{worst_live:.2f} ms ({worst_stw / worst_live:.1f}x)")

        if "live" in out:
            a = out["live"]["actions"]
            print(f"live: {a.count('copying')} steps spent copying over "
                  f"{out['live']['commits']} commits, "
                  f"{a.count('planning')} spent planning")
            t = torch.tensor(out["live"]["tpot"])
            c = torch.tensor(out["live"]["ctrl_ms"])
            k = min(3, args.steps)
            for i in (t - c).topk(k).indices.tolist() + t.topk(k).indices.tolist():
                print(f"  live step {i:>3} {out['live']['actions'][i]:<9} "
                      f"TPOT {t[i]:6.2f} ms, of which controller CPU {c[i]:6.2f} ms")

    dist.destroy_process_group()
    if any(result["bad"] for result in out.values()):
        raise RuntimeError("routable replica weights failed verification")


if __name__ == "__main__":
    main()
