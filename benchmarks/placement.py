"""Common placement controls and copy accounting for the benchmark drivers."""

import argparse
from dataclasses import dataclass
import time

import torch

from ReplicaPace.eplb_official import rebalance_experts
from ReplicaPace.planner import (
    CopyTask,
    attempted_layers,
    plan_cost_aware_redundant,
    plan_incremental_redundant,
    rank_load,
    static_phy2log,
)
from ReplicaPace.policy import AdaptiveLoadDetector


POLICIES = (
    "static", "legacy", "deepseek", "cost", "cost-no-penalty", "cost-no-min-gain",
    "cost-unlimited",
)
DETECTOR_POLICIES = ("cost-adaptive", "cost-no-fast-ema", "cost-no-hysteresis",
                     "cost-fixed-cooldown")
LIVE_ABLATIONS = {
    "live-progressive": dict(progressive_commit=True),
    "live-feedback": dict(contention_aware=True),
    "live-both": dict(progressive_commit=True, contention_aware=True),
}


def add_planning_arguments(parser: argparse.ArgumentParser) -> None:
    """Register CLI flags controlling imbalance detection, planning, and recovery."""
    parser.add_argument("--threshold", type=float, default=1.25)
    parser.add_argument("--ema-decay", type=float, default=0.9)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--check-every", type=int, default=4)
    parser.add_argument("--cooldown", type=int, default=8)
    parser.add_argument("--migration-penalty", type=float, default=0.002)
    parser.add_argument("--min-gain", type=float, default=0.005)
    parser.add_argument(
        "--max-copy-slots",
        type=int,
        help="per plan across all layers (default: half the layer capacity)",
    )
    parser.add_argument("--recovery-target", type=float, default=1.3)
    parser.add_argument("--recovery-window", type=int, default=4)


def validate_planning(args: argparse.Namespace) -> None:
    """Validate planner thresholds, EMA decay, copy budget, and recovery options."""
    if not 0 <= args.ema_decay < 1:
        raise ValueError("invalid planning or recovery parameters")
    if min(args.check_every, args.recovery_window) < 1:
        raise ValueError("invalid planning or recovery parameters")
    if min(args.warmup_steps, args.cooldown) < 0:
        raise ValueError("invalid planning or recovery parameters")
    if not 1 <= args.threshold < float("inf"):
        raise ValueError("invalid planning or recovery parameters")
    if not 1 <= args.recovery_target < float("inf"):
        raise ValueError("invalid planning or recovery parameters")
    if not 0 <= args.min_gain <= 1:
        raise ValueError("invalid planning or recovery parameters")
    if not 0 <= args.migration_penalty < float("inf"):
        raise ValueError("invalid planning or recovery parameters")
    if args.max_copy_slots is not None and args.max_copy_slots < 0:
        raise ValueError("invalid planning or recovery parameters")


def imbalance(layout: torch.Tensor, counts: torch.Tensor, world: int) -> torch.Tensor:
    """Return per-layer max/mean rank load ratio (1.0 when a layer sees zero tokens)."""
    load = rank_load(layout, counts, world)
    mean = load.mean(-1)
    ratio = (load.max(-1).values / mean.clamp_min(1e-9)).clamp_min(1)
    return torch.where(mean > 0, ratio, 1.0)


def live_slots_changed(old: torch.Tensor, new: torch.Tensor) -> int:
    """Count physical slots that receive a different live expert in ``new``."""
    return ((new != old) & (new >= 0)).count_nonzero().item()


def full_layout_copies(old: torch.Tensor, new: torch.Tensor, slots: int) -> list[CopyTask]:
    """Build deterministic copy tasks for an unconstrained DeepSeek EPLB layout."""
    result = []
    for layer, (before, after) in enumerate(zip(old.tolist(), new.tolist())):
        sources: dict[int, list[int]] = {}
        for slot, expert in enumerate(before):
            if expert >= 0:
                sources.setdefault(expert, []).append(slot)
        for dst, expert in enumerate(after):
            if expert < 0 or expert == before[dst]:
                continue
            dst_rank, dst_slot = divmod(dst, slots)
            available = sources[expert]
            # Prefer a local replica on dst_rank when one exists to avoid peer traffic.
            src = next((slot for slot in available if slot // slots == dst_rank), available[0])
            src_rank, src_slot = divmod(src, slots)
            result.append(CopyTask(layer, src_rank, src_slot, dst_rank, dst_slot, expert))
    return result


@dataclass
class Placement:
    """Planned physical layout, resulting copy tasks, and planner CPU duration."""

    layout: torch.Tensor
    tasks: list[CopyTask]
    planner_ms: float


class PlacementPolicy:
    """Use one trigger and commit cadence for all comparison algorithms."""

    def __init__(self, args: argparse.Namespace, world: int, name: str):
        self.args = args
        self.world = world
        self.name = name
        self.epr = args.experts // world
        self.slots = self.epr + args.redundant
        self.layout = static_phy2log(args.layers, world, self.epr, args.redundant)
        self.ema = torch.zeros((args.layers, args.experts))
        if name in DETECTOR_POLICIES:
            self.fast = torch.zeros_like(self.ema)
            self.detector = AdaptiveLoadDetector(
                args.layers,
                args.threshold,
                cooldown_steps=args.cooldown,
                adaptive_mix=name != "cost-no-fast-ema",
                hysteresis=name != "cost-no-hysteresis",
                adaptive_cooldown=name != "cost-fixed-cooldown",
            )
        else:
            self.fast = None
            self.detector = None
        self.last_attempt = -args.cooldown
        self.copy_budget = args.max_copy_slots
        if self.copy_budget is None:
            self.copy_budget = max(1, args.layers // 2) * world * args.redundant

    def _update_emas(self, counts: torch.Tensor) -> None:
        decay = self.args.ema_decay
        self.ema.mul_(decay).add_(counts, alpha=1 - decay)
        if self.fast is not None:
            fast_decay = min(0.6, decay)
            self.fast.mul_(fast_decay).add_(counts, alpha=1 - fast_decay)

    def _plan_layers(
        self, effective: torch.Tensor, peaks: torch.Tensor, layers: list[int]
    ) -> tuple[torch.Tensor, list[CopyTask]]:
        args, world = self.args, self.world
        if self.name == "deepseek":
            planned, _, _ = rebalance_experts(self.ema[layers], world * self.slots, 1, 1, world)
            layout = self.layout.clone()
            layout[layers] = planned
            return layout, full_layout_copies(self.layout, layout, self.slots)

        common = (effective, world, self.epr, args.redundant, self.layout)
        if self.name == "legacy":
            layout, _, _, tasks = plan_incremental_redundant(*common, layers=layers)
            return layout, tasks

        if self.detector is None:
            layers.sort(key=lambda layer: (-peaks[layer].item(), layer))
        min_gain = 0 if self.name == "cost-no-min-gain" else args.min_gain
        penalty = 0 if self.name == "cost-no-penalty" else args.migration_penalty
        budget = None if self.name == "cost-unlimited" else self.copy_budget
        layout, _, _, tasks = plan_cost_aware_redundant(
            *common,
            layers=layers,
            min_gain=min_gain,
            migration_penalty=penalty,
            max_copy_slots=budget,
        )
        return layout, tasks

    def observe(self, counts: torch.Tensor, step: int) -> Placement | None:
        """Update traffic EMAs and emit a new placement when trigger conditions fire."""
        args = self.args
        self._update_emas(counts)
        if self.name == "static" or step + 1 < args.warmup_steps or (step + 1) % args.check_every:
            return None
        if self.detector is None and step - self.last_attempt < args.cooldown:
            return None

        effective = (
            self.ema if self.detector is None else self.detector.observe(self.fast, self.ema)
        )
        peaks = imbalance(self.layout, effective, self.world)
        if self.detector is None:
            layers = (peaks > args.threshold).nonzero().flatten().tolist()
        else:
            layers = self.detector.candidates(peaks, step)
        if not layers:
            return None

        self.last_attempt = step
        start = time.perf_counter_ns()
        layout, tasks = self._plan_layers(effective, peaks, layers)
        if self.detector is not None:
            attempted = attempted_layers(layers, self.layout, layout, tasks, self.copy_budget)
            self.detector.mark_planned(attempted, step)
        planner_ms = (time.perf_counter_ns() - start) / 1e6
        return Placement(layout, tasks, planner_ms)
