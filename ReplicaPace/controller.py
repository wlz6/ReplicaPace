"""Versioned asynchronous migration over a fixed-cadence EP control group."""

import hashlib
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from enum import Enum

import torch
import torch.distributed as dist

from .planner import (
    _diff_tasks, attempted_layers, log2phy_from_phy2log, plan_cost_aware_redundant,
    plan_incremental_redundant, rank_load, static_phy2log,
)
from .policy import AdaptiveLoadDetector, CopyFeedback, adaptive_copy_budget


def rank_local_tables(log2phy, rank, slots_per_rank, out_l, out_c):
    """Write the rank's packed, layer-local inverse routes into the outputs."""
    src = log2phy.cpu()
    if src.shape[:2] != out_l.shape[:2] or out_l.shape[:2] != out_c.shape:
        raise ValueError("inconsistent routing table shapes")
    keep = (src >= 0) & (src.div(slots_per_rank, rounding_mode="floor") == rank)
    counts = keep.sum(-1)
    if bool((counts > out_l.shape[-1]).any()):
        raise ValueError("rank-local routing table has insufficient replica capacity")
    local = torch.where(keep, src % slots_per_rank, -1)
    if out_l.size(-1) == 1:
        out_l[..., 0] = local.amax(-1)
        out_c.copy_(counts)
        return out_l, out_c
    packed = local.gather(-1, torch.argsort((~keep).int(), dim=-1, stable=True))
    width = min(packed.shape[-1], out_l.shape[-1])
    out_l.fill_(-1)
    out_l[..., :width] = packed[..., :width]
    out_c.copy_(counts)
    return out_l, out_c


def _fingerprint(data):
    digest = hashlib.blake2b(data, digest_size=16).digest()
    return tuple(int.from_bytes(digest[i:i + 4], "little") for i in range(0, 16, 4))


class State(Enum):
    IDLE = 0
    PLANNING = 1
    COPYING = 2
    DISABLED = 3
    CLOSED = 4


@dataclass(frozen=True)
class _Plan:
    id: int
    base_version: int
    layout: torch.Tensor
    withdrawn: torch.Tensor
    routes: tuple
    hold_routes: tuple | None
    tasks: list
    layer_copy_ends: dict
    attempted_layers: list
    digest: tuple
    elapsed_ms: float


# Wire header layout (exact integers fit float64's 53-bit significand):
#   [0:6]   common state: (step, layout_version, *config_fingerprint[0:4])
#   [6:11]  proposed plan: (plan_id, *layout_digest[0:4])
#   [11]    copy_plan_id (active plan for bitmap mode, ready plan otherwise)
#   [12]    failure_flag (1 if local rank hit an error)
#   [13:]   one uint32 word per 32 layers in progressive mode
_HEADER_COMMON = slice(0, 6)
_HEADER_PLAN = slice(6, 11)
_HEADER_PLAN_ID = 6
_HEADER_COPY_ID = 11
_HEADER_FAILED = 12
_HEADER_SIZE = 13
_BITMAP_WORD_MASK = (1 << 32) - 1
_PROTOCOL_VERSION = 2


@dataclass(frozen=True)
class _RoundHeader:
    common: tuple
    plan: tuple
    proposed_id: float
    copy_id: float
    failed: bool


def _pack_header(step, layout_version, config, proposed, copy_id, failed):
    plan_id = proposed.id if proposed is not None else 0
    digest = proposed.digest if proposed is not None else (0, 0, 0, 0)
    return (step, layout_version, *config, plan_id, *digest, copy_id, int(failed))


def _unpack_header(packet):
    raw = tuple(packet[:_HEADER_SIZE].tolist())
    return _RoundHeader(
        common=raw[_HEADER_COMMON],
        plan=raw[_HEADER_PLAN],
        proposed_id=raw[_HEADER_PLAN_ID],
        copy_id=raw[_HEADER_COPY_ID],
        failed=bool(raw[_HEADER_FAILED]),
    )


class ReplicaPaceController:
    """Call once per logical decode step, after enqueueing inference.

    All EP ranks call on_step in the same order. GPU inference and on_step
    share one stream. Distributed deployments use a dedicated Gloo group.
    The caller owns the swapper and closes it after closing the controller.
    """

    def __init__(self, swapper, shard, num_layers=1, num_ranks=8,
                 experts_per_rank=32, redundant_per_rank=4, threshold=1.35,
                 ema_decay=0.9, warmup_steps=20, layers_per_step=4,
                 cooldown_steps=20, check_every=8, snapshot_buffers=4,
                 group=None, *, timeout_s=30.0, planner="cost-aware",
                 max_copy_slots=None, min_gain=0.005, migration_penalty=0.002,
                 adaptive_detection=False, detector_options=None, fast_ema_decay=0.6,
                 adaptive_schedule=False, progressive_commit=False, contention_aware=False):
        self.sw, self.shard = swapper, shard
        self.num_layers, self.num_ranks = num_layers, num_ranks
        self.epr, self.red = experts_per_rank, redundant_per_rank
        self.spr = self.epr + self.red
        self.threshold, self.decay = threshold, ema_decay
        self.warmup, self.cooldown = warmup_steps, cooldown_steps
        self.check_every, self.layers_per_step = check_every, layers_per_step
        self.timeout_s = timeout_s
        detector_options = dict(detector_options or {})
        self._validate_init_args(
            snapshot_buffers=snapshot_buffers,
            planner=planner,
            max_copy_slots=max_copy_slots,
            min_gain=min_gain,
            migration_penalty=migration_penalty,
            adaptive_detection=adaptive_detection,
            detector_options=detector_options,
            fast_ema_decay=fast_ema_decay,
            adaptive_schedule=adaptive_schedule,
        )

        self._planner = (plan_incremental_redundant if planner == "legacy"
                         else plan_cost_aware_redundant)
        self._planner_kwargs = ({} if planner == "legacy" else dict(
            max_copy_slots=max_copy_slots, min_gain=min_gain, migration_penalty=migration_penalty))
        self._detector = (AdaptiveLoadDetector(
            num_layers, threshold, cooldown_steps=cooldown_steps, **detector_options)
            if adaptive_detection else None)
        self._fast_decay = fast_ema_decay
        self._adaptive_schedule = adaptive_schedule
        self._progressive_commit = progressive_commit
        if contention_aware and not adaptive_schedule:
            raise ValueError("contention feedback requires adaptive scheduling")
        self.feedback = CopyFeedback(self.layers_per_step * self.red) if contention_aware else None
        self._feedback_load = 0.0
        self._timed_transport = hasattr(swapper, "batch_elapsed_ms")

        self.device = shard.log2phy.device
        self._cuda = self.device.type == "cuda"
        self._stream = torch.cuda.current_stream(self.device) if self._cuda else None
        self._owner = threading.get_ident()
        self._base = static_phy2log(num_layers, num_ranks, self.epr, self.red)
        self.phy2log = self._base.clone()
        self.routing_phy2log = self.phy2log
        self.stats = torch.zeros(num_layers, num_ranks * self.epr)
        self.ema = torch.zeros_like(self.stats)
        self._counts_device = None
        self._fast_ema = torch.zeros_like(self.ema) if adaptive_detection else None
        self._stats_size = self.stats.numel()
        self._bitmap_shifts = range(0, num_layers, 32) if progressive_commit else ()
        self._header_size = _HEADER_SIZE + len(self._bitmap_shifts)
        packet_size = self._header_size + self._stats_size * (2 if adaptive_detection else 1)
        self._buffer_index = 0
        self._buffers = [torch.empty(packet_size, dtype=torch.float64,
                                     pin_memory=self._cuda) for _ in range(snapshot_buffers)]
        self._config = _fingerprint(repr((_PROTOCOL_VERSION, num_layers, num_ranks, self.epr, self.red,
                                        threshold, ema_decay, warmup_steps,
                                        cooldown_steps, check_every, planner,
                                        self._planner_kwargs, adaptive_detection, adaptive_schedule,
                                        sorted(detector_options.items()), fast_ema_decay,
                                        layers_per_step, progressive_commit, contention_aware)).encode()
                                    + self._base.numpy().tobytes())

        self._init_shard_routes()
        self._init_control_group(group)

        self.state = State.IDLE
        self.step = self.commits = self.plans = 0
        self.snapshot_version = self.layout_version = self.last_plan_id = 0
        self.planner_ms = 0.0
        self.migration_slots = self.migration_completed_slots = self.copy_batches = 0
        self.migration_ms = 0.0
        self._bandwidth = self._tpot = 0.0
        self._baseline_tpot = None
        self._batch_slots = 0
        self._copy_pressure = 1.0
        self.last_commit = -cooldown_steps
        self.pending = []
        self._copy_start_slots = self._committed_layers = 0
        self.event = None
        self.failure = None
        self._plan = self._planning = self._round = None
        self._plan_started = 0.0
        self._snapshot_examined = 0
        self._init_executors()

    def _validate_init_args(self, *, snapshot_buffers, planner, max_copy_slots,
                            min_gain, migration_penalty, adaptive_detection,
                            detector_options, fast_ema_decay, adaptive_schedule):
        if (min(self.num_layers, self.num_ranks, self.epr, self.check_every,
                self.layers_per_step, snapshot_buffers) < 1 or
                min(self.red, self.cooldown, self.warmup) < 0 or
                not math.isfinite(self.timeout_s) or self.timeout_s <= 0 or
                not math.isfinite(self.threshold) or self.threshold < 1 or
                not 0 <= self.decay < 1):
            raise ValueError("invalid ReplicaPace configuration")
        if planner not in {"legacy", "cost-aware"}:
            raise ValueError("planner must be legacy or cost-aware")
        if (max_copy_slots is not None and (not isinstance(max_copy_slots, int) or
                max_copy_slots < 0) or not 0 <= min_gain <= 1 or
                not math.isfinite(migration_penalty) or migration_penalty < 0):
            raise ValueError("invalid migration objective")
        if planner == "legacy" and max_copy_slots is not None:
            raise ValueError("the copy budget requires the cost-aware planner")
        if adaptive_detection and not 0 <= fast_ema_decay <= self.decay:
            raise ValueError("fast EMA decay must lie between zero and the slow EMA decay")
        if detector_options and not adaptive_detection:
            raise ValueError("detector options require adaptive detection")
        if adaptive_schedule and (not hasattr(self.sw, "batch_elapsed_ms") or
                                  getattr(self.sw, "slot_bytes", 0) <= 0):
            raise ValueError("adaptive scheduling requires a transfer with byte and event timing")
        if not 0 <= self.sw.rank < self.num_ranks or (
                getattr(self.sw, "world_size", self.num_ranks) != self.num_ranks):
            raise ValueError("swapper rank or EP size disagrees with controller")
        expected_shape = (self.num_layers, self.num_ranks * self.epr)
        if (self.shard.log2phy.ndim != 3 or
                self.shard.log2phy.shape[:2] != expected_shape or
                self.shard.logcnt.shape != expected_shape or
                self.shard.logcnt.device != self.shard.log2phy.device or
                any(t.dtype != torch.int32 for t in (self.shard.log2phy, self.shard.logcnt))):
            raise ValueError("invalid shard routing tables")

    def _init_shard_routes(self):
        self._base_routes = self._routes(self._base)
        if any(not torch.equal(actual.cpu(), expected) for actual, expected in
               zip((self.shard.log2phy, self.shard.logcnt), self._base_routes)):
            raise ValueError("shard must start with the Pinned-Base routes")
        self._staged_l = torch.empty_like(self.shard.log2phy)
        self._staged_c = torch.empty_like(self.shard.logcnt)
        self._install(self._base_routes)

    def _init_control_group(self, group):
        self.group = group
        self._own_group = self.group is None and dist.is_initialized()
        if self._own_group:
            if dist.get_world_size() != self.num_ranks or dist.get_rank() != self.sw.rank:
                raise ValueError("default EP group disagrees with swapper rank or EP size")
            self.group = dist.new_group(backend="gloo", timeout=timedelta(seconds=self.timeout_s))
        if self.group is not None and (
                dist.get_backend(self.group) != "gloo" or
                dist.get_world_size(self.group) != self.num_ranks or
                dist.get_rank(self.group) != self.sw.rank):
            raise ValueError("expected a rank-matched Gloo EP group")
        if self.group is None:
            return
        config = torch.tensor(self._config, dtype=torch.int64)
        configs = [torch.empty_like(config) for _ in range(self.num_ranks)]
        try:
            dist.all_gather(configs, config, group=self.group, async_op=True).wait(
                timeout=timedelta(seconds=self.timeout_s))
            if any(not torch.equal(config, other) for other in configs):
                raise ValueError("Ranks disagree on initial EP configuration or base layout")
        except Exception:
            if self._own_group:
                dist.destroy_process_group(self.group)
            raise

    def _init_executors(self):
        self._planner_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="replicapace-plan")
        self._stats_executor = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="replicapace-stats")
                                if self.group is not None else None)
        # Spawn worker threads eagerly so the first migration step avoids thread-creation jitter.
        self._planner_executor.submit(threading.get_ident).result()
        if self._stats_executor is not None:
            self._stats_executor.submit(threading.get_ident).result()

    def _check_caller(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError("controller must be driven by its owner thread")
        if self._cuda and torch.cuda.current_stream(self.device) != self._stream:
            raise RuntimeError("controller must be driven on its original inference stream")

    def record(self, counts):
        if counts.shape != self.ema.shape:
            raise ValueError("expected counts shaped [layers, logical experts]")
        if self._counts_device is None:
            if counts.device.type != "cpu" and counts.device != self.device:
                raise ValueError("counts must reside on CPU or the inference GPU")
            self._counts_device = counts.device
            if counts.is_cuda:
                self.ema = torch.zeros_like(self.stats, device=counts.device)
                if self._fast_ema is not None:
                    self._fast_ema = torch.zeros_like(self.ema)
        if counts.device != self._counts_device:
            raise ValueError("keep expert counts on the same device for every step")
        self.ema.mul_(self.decay).add_(counts, alpha=1.0 - self.decay)
        if self._fast_ema is not None:
            self._fast_ema.mul_(self._fast_decay).add_(counts, alpha=1.0 - self._fast_decay)

    def layer_imbalance(self):
        load = rank_load(self.phy2log, self.stats, self.num_ranks)
        mean = load.mean(-1)
        return torch.where(mean > 0, (load.max(-1).values / mean).clamp_min(1.0), 1.0)

    def imbalance(self):
        return self.layer_imbalance().mean().item()

    def _routes(self, layout, inverse=None):
        if inverse is None:
            _, inverse, _ = log2phy_from_phy2log(layout, self.num_ranks * self.epr)
        l = torch.empty(self.shard.log2phy.shape, dtype=torch.int32, pin_memory=self._cuda)
        c = torch.empty(self.shard.logcnt.shape, dtype=torch.int32, pin_memory=self._cuda)
        return rank_local_tables(inverse, self.sw.rank, self.spr, l, c)

    def _install(self, routes, layers=None):
        rows = (slice(None),) if layers is None else (slice(l, l + 1) for l in layers)
        for row in rows:
            self._staged_l[row].copy_(routes[0][row], non_blocking=self._cuda)
            self._staged_c[row].copy_(routes[1][row], non_blocking=self._cuda)
        # Unmodified staging rows already describe the installed routes.
        self.sw.commit(self.shard.log2phy, self._staged_l, self.shard.logcnt, self._staged_c)

    def _make_plan(self, plan_id, version, stats, old, hot):
        started = time.perf_counter()
        layout, inverse, _, tasks = self._planner(
            stats, self.num_ranks, self.epr, self.red, prev_phy2log=old, layers=hot,
            **self._planner_kwargs)
        base = self._base.view(self.num_layers, self.num_ranks, self.spr)
        if (layout.shape != self._base.shape or
                not torch.equal(layout.view_as(base)[..., :self.epr], base[..., :self.epr]) or
                tasks != _diff_tasks(layout, old, self.num_ranks, self.epr, self.red)):
            raise ValueError("migration plan violates the Pinned-Base copy contract")
        # Only occupied copy destinations require a temporary routing table.
        changed = layout != old
        overwrite = changed & (layout >= 0) & (old >= 0)
        withdrawn, hold_routes = old, None
        if overwrite.any():
            withdrawn = old.masked_fill(overwrite, -1)
            hold_routes = self._routes(withdrawn)
        attempted = attempted_layers(hot, old, layout, tasks, self._planner_kwargs.get("max_copy_slots"))
        if self._progressive_commit or (self._adaptive_schedule and tasks):
            peaks = rank_load(old, stats, self.num_ranks).max(-1).values
            gains = (peaks - rank_load(layout, stats, self.num_ranks).max(-1).values).tolist()
            weights = stats.tolist()
            tasks.sort(key=lambda t: (-gains[t.layer], -weights[t.layer][t.expert],
                                      t.layer, t.dst_rank, t.dst_slot))
        layer_copy_ends = {}
        if self._progressive_commit:
            # Keep removals in the commit sequence even when they need no DMA.
            layers = changed.any(-1).nonzero().flatten().tolist()
            layers.sort(key=lambda layer: (-gains[layer], layer))
            grouped = {layer: [] for layer in layers}
            for task in tasks:
                grouped[task.layer].append(task)
            local_tasks = []
            for layer, batch in grouped.items():
                local = self.sw.local_tasks(batch, self.spr)
                local_tasks.extend(local)
                # A rank with no destination in this layer is ready immediately.
                layer_copy_ends[layer] = len(local_tasks) if local else 0
        else:
            local_tasks = self.sw.local_tasks(tasks, self.spr)
        digest = _fingerprint(layout.numpy().tobytes() + repr(tuple(tasks)).encode())
        return _Plan(plan_id, version, layout, withdrawn, self._routes(layout, inverse),
                     hold_routes, local_tasks, layer_copy_ends, attempted, digest,
                     (time.perf_counter() - started) * 1e3)

    def _start_plan(self):
        if self._snapshot_examined == self.snapshot_version:
            return False
        self._snapshot_examined = self.snapshot_version
        imbalance = self.layer_imbalance()
        if self._detector is None:
            hot = (imbalance > self.threshold).nonzero().flatten().tolist()
            if self._adaptive_schedule:
                scores = imbalance.tolist()
                hot.sort(key=lambda layer: (-scores[layer], layer))
        else:
            hot = self._detector.candidates(imbalance, self.snapshot_version)
        if not hot:
            return False
        self._copy_pressure = float(imbalance[hot].max())
        self.state = State.PLANNING
        self._plan_started = time.monotonic()
        self._planning = self._planner_executor.submit(
            self._make_plan, self.snapshot_version, self.layout_version, self.stats,
            self.phy2log, hot)
        return True

    def _begin_copy(self):
        plan = self._plan
        if plan.base_version != self.layout_version or plan.id <= self.last_plan_id:
            raise RuntimeError("rejected stale migration plan")
        self.last_plan_id = plan.id
        self.plans += 1
        self.planner_ms += plan.elapsed_ms
        if self._detector is not None:
            self._detector.mark_planned(plan.attempted_layers, self.step)
        if torch.equal(plan.layout, self.phy2log):
            self._plan = None
            self.state = State.IDLE
            self.last_commit = self.step
            return "idle"
        self.state = State.COPYING
        # Dispatch uses the same global routes on every rank. Retract all
        # overwrite destinations before local copy budgets can diverge.
        if plan.hold_routes is not None:
            self._install(plan.hold_routes)
            self.routing_phy2log = plan.withdrawn
        self.pending = plan.tasks
        self._copy_start_slots = self.migration_completed_slots
        self._committed_layers = 0
        if self._progressive_commit:
            self._plan_started = time.monotonic()
        return "copying"

    def _ready_layers(self):
        completed = self.migration_completed_slots - self._copy_start_slots
        return sum(1 << layer for layer, end in self._plan.layer_copy_ends.items()
                   if end <= completed)

    def _commit(self, ready=None):
        plan = self._plan
        if self.state is not State.COPYING or plan.id != self.last_plan_id:
            raise RuntimeError("migration commit is stale or copies are incomplete")
        layers, done = None, True
        if self._progressive_commit:
            if not ready or ready & (~self._ready_layers() | self._committed_layers):
                raise RuntimeError("layer commit is stale or copies are incomplete")
            self._committed_layers |= ready
            done = self._committed_layers.bit_count() == len(plan.layer_copy_ends)
            layers = [layer for layer in plan.layer_copy_ends if ready & (1 << layer)]
        elif plan.base_version != self.layout_version or self.pending or self.event is not None:
            raise RuntimeError("migration commit is stale or copies are incomplete")
        self._install(plan.routes, None if done else layers)
        if done:
            self.phy2log = self.routing_phy2log = plan.layout
            self._plan = None
            self.state = State.IDLE
        else:
            committed, routing = self.phy2log.clone(), self.routing_phy2log.clone()
            committed[layers] = routing[layers] = plan.layout[layers]
            self.phy2log, self.routing_phy2log = committed, routing
            self._plan_started = time.monotonic()
        self.layout_version += 1
        self.commits += 1
        self.last_commit = self.step
        return "commit"

    def _disable(self):
        # Every in-flight copy targets a redundant slot. Pinned routes remain
        # valid even when a DMA partially wrote a withdrawn slot.
        if not torch.equal(self.routing_phy2log, self._base):
            self._install(self._base_routes)
        self.phy2log = self.routing_phy2log = self._base.clone()
        self.layout_version += 1
        self.pending = []
        self._plan = None
        self.state = State.DISABLED
        return "disabled"

    def _finish_completed_batch(self):
        """Reap a completed copy batch and update observed transfer bandwidth."""
        if self.event is None or not self.event.query():
            return
        self.migration_completed_slots += self._batch_slots
        if self._timed_transport:
            elapsed = self.sw.batch_elapsed_ms(self.event)
            self.migration_ms += elapsed
            if elapsed > 0:
                observed = self._batch_slots * self.sw.slot_bytes * 1000 / elapsed
                self._bandwidth = (0.8 * self._bandwidth + 0.2 * observed
                                   if self._bandwidth else observed)
        self.event = None
        if self._progressive_commit:
            self._plan_started = time.monotonic()

    def _dispatch_next_batch(self):
        """Submit the next paced copy batch when no copy is currently in flight."""
        if self.event is not None or not self.pending:
            return
        cap = self.layers_per_step * self.red
        if self._adaptive_schedule:
            baseline = self._baseline_tpot if self.feedback is None else self.feedback.comparable_baseline
            cap = adaptive_copy_budget(
                len(self.pending), self.sw.slot_bytes, self._tpot, self._bandwidth,
                self._copy_pressure, cap, baseline_tpot_ms=baseline)
        if self.feedback is not None:
            cap = self.feedback.budget(cap)
            if cap == 0:
                return
        batch, self.pending = self.pending[:cap], self.pending[cap:]
        self.event = (self.sw.pull_batch(batch, timing=True) if self._timed_transport
                      else self.sw.pull_batch(batch))
        self._batch_slots = len(batch)
        self.migration_slots += len(batch)
        self.copy_batches += 1

    def _progress(self):
        if self.failure is not None:
            return
        try:
            if self._planning is not None and self._planning.done():
                future, self._planning = self._planning, None
                self._plan = future.result()
            if self.state in (State.PLANNING, State.COPYING):
                if time.monotonic() - self._plan_started > self.timeout_s:
                    raise TimeoutError("migration exceeded its deadline")
            if self.state is State.COPYING:
                self._finish_completed_batch()
                self._dispatch_next_batch()
        except Exception as exc:
            # Advertise the failure before letting peers publish this plan.
            self.failure = exc

    def _gather(self, packet, event, deadline):
        if event is not None:
            while not event.query():
                if time.monotonic() >= deadline:
                    raise TimeoutError("CUDA statistics snapshot did not complete")
                time.sleep(0.0002)
        gathered = [torch.empty_like(packet) for _ in range(self.num_ranks)]
        work = dist.all_gather(gathered, packet, group=self.group, async_op=True)
        work.wait(timeout=timedelta(seconds=max(0.001, deadline - time.monotonic())))
        return gathered

    def _submit_round(self):
        packet = self._buffers[self._buffer_index]
        self._buffer_index = (self._buffer_index + 1) % len(self._buffers)
        proposed = self._plan if self.state is State.PLANNING else None
        copying = self.state is State.COPYING
        copy_id = (self.last_plan_id if copying and
                   (self._progressive_commit or (self.event is None and not self.pending)) else 0)
        ready = self._ready_layers() if copying and self._progressive_commit else 0
        header = _pack_header(self.step, self.layout_version, self._config,
                              proposed, copy_id, self.failure is not None)
        words = ((ready >> shift) & _BITMAP_WORD_MASK for shift in self._bitmap_shifts)
        packet[:self._header_size] = torch.tensor((*header, *words), dtype=packet.dtype)
        async_snapshot = self.ema.is_cuda
        stats_end = self._header_size + self._stats_size
        packet[self._header_size:stats_end].copy_(
            self.ema.flatten(), non_blocking=async_snapshot)
        if self._fast_ema is not None:
            packet[stats_end:].copy_(
                self._fast_ema.flatten(), non_blocking=async_snapshot)
        event = None
        if async_snapshot:
            event = torch.cuda.Event()
            event.record(self._stream)
        if self._stats_executor is None:
            if event is not None:
                event.synchronize()
            return self._apply_round([packet], self.step)
        self._round = (self.step, self._stats_executor.submit(
            self._gather, packet, event, time.monotonic() + self.timeout_s))
        return None

    def _apply_round(self, packets, step):
        headers = [_unpack_header(packet) for packet in packets]
        if any(h.common != (step, self.layout_version, *self._config) for h in headers):
            self.failure = RuntimeError("Ranks disagree on snapshot, base layout or configuration")
        if self.failure is not None or any(h.failed for h in headers):
            self.failure = self.failure or RuntimeError("migration failed on another EP rank")
            return self._disable()
        samples = torch.stack([p[self._header_size:] for p in packets])
        merged = samples.sum(0).float()
        self.snapshot_version = step
        if not torch.isfinite(merged).all() or (samples < 0).any():
            self.failure = ValueError("expert statistics must be finite and non-negative")
            return self._disable()
        self.stats = merged[:self._stats_size].view_as(self.stats)
        if self.feedback is not None:
            base_load = self.stats.view(self.num_layers, self.num_ranks, self.epr).sum(-1)
            self._feedback_load = base_load.amax(-1).sum().item() / (1 - self.decay ** step)
        if self._detector is not None:
            self.stats = self._detector.observe(merged[self._stats_size:].view_as(self.stats),
                                                self.stats)
        if all(h.proposed_id for h in headers):
            if len({h.plan for h in headers}) != 1:
                self.failure = RuntimeError("Ranks proposed different migration plans")
                return self._disable()
            return self._begin_copy()
        if self.state is State.COPYING and self._progressive_commit:
            if {h.copy_id for h in headers} != {self.last_plan_id}:
                self.failure = RuntimeError("Ranks are copying different plans")
                return self._disable()
            ready = ~self._committed_layers
            for packet in packets:
                words = packet[_HEADER_SIZE:self._header_size].tolist()
                ready &= sum(int(word) << shift for word, shift in zip(words, self._bitmap_shifts))
            return self._commit(ready) if ready else None
        if all(h.copy_id for h in headers):
            if {h.copy_id for h in headers} != {self.last_plan_id}:
                self.failure = RuntimeError("Ranks completed different migration plans")
                return self._disable()
            return self._commit()
        return None

    def _update_tpot_ema(self, tpot_ms):
        """Update current and idle-baseline TPOT EMAs for adaptive copy pacing."""
        if tpot_ms is None:
            return
        if not math.isfinite(tpot_ms) or tpot_ms <= 0:
            raise ValueError("TPOT must be a finite, positive number of milliseconds")
        self._tpot = 0.8 * self._tpot + 0.2 * tpot_ms if self._tpot else tpot_ms
        if self.feedback is not None:
            self.feedback.observe(tpot_ms, self._tpot, self._feedback_load, self.state is State.IDLE)
        elif self.state is State.IDLE:
            self._baseline_tpot = (0.95 * self._baseline_tpot + 0.05 * tpot_ms
                                   if self._baseline_tpot is not None else tpot_ms)

    def _collect_round_result(self):
        if self._round is None:
            return None
        step, future = self._round
        self._round = None
        try:
            return self._apply_round(future.result(timeout=self.timeout_s), step)
        except Exception as exc:
            self.failure = exc
            self._disable()
            raise RuntimeError("EP coordination failed") from exc

    def _advance_migration(self, action):
        self._progress()
        if self._stats_executor is not None:
            return action
        # Without a collective group, this rank drives state transitions directly.
        if self.failure is not None:
            return self._disable()
        if self.state is State.PLANNING and self._plan is not None:
            return self._begin_copy()
        if self.state is State.COPYING:
            if self._progressive_commit:
                ready = self._ready_layers() & ~self._committed_layers
                return self._commit(ready) if ready else action
            if not self.pending and self.event is None:
                return self._commit()
        return action

    def _resolve_step_action(self, action):
        if action == "commit" or (action is not None and self.state is not State.COPYING):
            return action
        if self.state is State.COPYING:
            return "copying"
        if self.state is State.PLANNING:
            return "planning"
        if self.step < self.warmup:
            return "warmup"
        if self._detector is None and self.step - self.last_commit < self.cooldown:
            return "cooldown"
        return "planning" if self.failure is None and self._start_plan() else "idle"

    def on_step(self, counts, *, tpot_ms=None):
        """Fold counts and progress migration after the current inference step.

        Pass the most recent completed end-to-end step time in milliseconds to
        allow adaptive scheduling to react to latency and transfer interference.
        """
        self._check_caller()
        if self.state is State.CLOSED:
            raise RuntimeError("controller is closed")
        if self.state is State.DISABLED:
            return "disabled"
        self._update_tpot_ema(tpot_ms)
        self.step += 1
        self.record(counts)
        action = self._collect_round_result()
        if self.state is State.DISABLED:
            return "disabled"
        action = self._advance_migration(action)
        if self.state is State.DISABLED:
            return "disabled"
        if self.step % self.check_every == 0:
            action = self._submit_round() or action
        return self._resolve_step_action(action)

    def close(self):
        """Drain background operations. Close on every rank at the same step."""
        self._check_caller()
        if self.state is State.CLOSED:
            return
        try:
            if self.state is State.COPYING:
                self._disable()
            if self._round is not None:
                self._round[1].result(timeout=self.timeout_s)
            if self._cuda:
                self._stream.synchronize()
        finally:
            self._planner_executor.shutdown(wait=True, cancel_futures=True)
            if self._stats_executor is not None:
                self._stats_executor.shutdown(wait=True, cancel_futures=True)
            if self._own_group:
                dist.destroy_process_group(self.group)
            self.state = State.CLOSED

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
