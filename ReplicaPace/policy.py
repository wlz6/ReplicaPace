"""Deterministic load detection and local copy budgeting for EPLB."""

import math

import torch


class AdaptiveLoadDetector:
    """Evaluate globally reduced fast and slow EMAs at the same snapshot on each rank."""

    def __init__(
        self,
        num_layers: int,
        enter_threshold: float,
        exit_threshold: float | None = None,
        *,
        shift_enter: float = 0.25,
        shift_exit: float = 0.1,
        cooldown_steps: int = 20,
        adaptive_mix: bool = True,
        hysteresis: bool = True,
        adaptive_cooldown: bool = True,
    ):
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if cooldown_steps < 0:
            raise ValueError("cooldown_steps must be non-negative")
        if not math.isfinite(enter_threshold) or enter_threshold < 1:
            raise ValueError("enter_threshold must be finite and at least 1")
        if exit_threshold is None:
            exit_threshold = max(1.0, enter_threshold - 0.1)
        if not math.isfinite(exit_threshold) or not 1 <= exit_threshold <= enter_threshold:
            raise ValueError("exit_threshold must lie in [1, enter_threshold]")
        if not 0 <= shift_exit < shift_enter <= 1:
            raise ValueError("shift thresholds must satisfy 0 <= shift_exit < shift_enter <= 1")
        self.num_layers = num_layers
        self.enter_threshold = enter_threshold
        self.exit_threshold = exit_threshold if hysteresis else enter_threshold
        self.shift_enter = shift_enter
        self.shift_exit = shift_exit if hysteresis else shift_enter
        self.cooldown_steps = cooldown_steps
        self.adaptive_mix = adaptive_mix
        self.adaptive_cooldown = adaptive_cooldown
        self._shifted = torch.zeros(num_layers, dtype=torch.bool)
        self._hot = torch.zeros_like(self._shifted)
        self._hot_since = [0] * num_layers
        self._last_plan = [-cooldown_steps] * num_layers

    def observe(self, fast: torch.Tensor, slow: torch.Tensor) -> torch.Tensor:
        """Blend toward the fast EMA during a change in token distribution."""
        if fast.ndim != 2 or fast.shape[0] != self.num_layers or fast.shape != slow.shape:
            raise ValueError("expected fast and slow EMAs with matching shape [num_layers, experts]")
        if fast.device.type != "cpu" or slow.device.type != "cpu":
            raise ValueError("fast and slow EMAs must reside on CPU")
        if fast.dtype != slow.dtype or not fast.is_floating_point():
            raise ValueError("fast and slow EMAs must have the same floating-point dtype")
        if not torch.isfinite(fast).all() or not torch.isfinite(slow).all():
            raise ValueError("load EMAs must be finite")
        if (fast < 0).any() or (slow < 0).any():
            raise ValueError("load EMAs must be non-negative")

        # Normalize fast and slow EMAs into probability distributions so pure
        # volume scaling yields zero distance. Half the L1 difference is the
        # Total Variation (TV) distance in [0, 1] (fraction of mass that shifted).
        fast_sum = fast.sum(-1, keepdim=True, dtype=torch.float64)
        slow_sum = slow.sum(-1, keepdim=True, dtype=torch.float64)
        fast_dist = fast / torch.where(fast_sum > 0, fast_sum, 1.0)
        slow_dist = slow / torch.where(slow_sum > 0, slow_sum, 1.0)
        distance = (fast_dist - slow_dist).abs().sum(-1) * 0.5

        # Hysteresis avoids flapping around one cutoff: enter shifted state at
        # TV >= shift_enter and stay shifted until TV falls to <= shift_exit.
        measured = (fast_sum.squeeze(-1) > 0) & (slow_sum.squeeze(-1) > 0)
        self._shifted = measured & (
            (distance >= self.shift_enter)
            | (self._shifted & (distance > self.shift_exit))
        )

        if not self.adaptive_mix:
            return slow
        # During a shift, ramp mix from 0 toward 1 (full fast EMA at shift_enter);
        # if slow EMA is zero (cold start), fall back directly to fast EMA.
        mix = torch.where(self._shifted, (distance / self.shift_enter).clamp(max=1.0), 0.0)
        mix = torch.where(slow_sum.squeeze(-1) == 0, 1.0, mix)
        return torch.lerp(slow, fast, mix[:, None].to(slow.dtype))

    def candidates(self, imbalance: torch.Tensor, step: int) -> list[int]:
        """Return eligible hot layers, ordered by load and time since their last attempt."""
        if imbalance.shape != (self.num_layers,) or imbalance.device.type != "cpu":
            raise ValueError("expected a 1D CPU imbalance tensor of length num_layers")
        if not torch.isfinite(imbalance).all() or (imbalance < 1).any():
            raise ValueError("layer imbalance scores must be finite and at least 1")
        if step < 0:
            raise ValueError("step must be non-negative")

        # Hysteresis on hot state: become hot above enter_threshold and stay hot
        # until imbalance recovers to or below exit_threshold.
        hot = (imbalance > self.enter_threshold) | (self._hot & (imbalance > self.exit_threshold))
        for layer in (hot & ~self._hot).nonzero().flatten().tolist():
            self._hot_since[layer] = step
        self._hot = hot

        scores = imbalance.tolist()
        urgent = self._shifted.tolist()
        eligible = []
        for layer in hot.nonzero().flatten().tolist():
            # Shifted layers retry 4x sooner; steady hot layers double their
            # cooldown after a prior attempt to avoid planning thrash.
            cooldown = self.cooldown_steps
            if self.adaptive_cooldown:
                if urgent[layer]:
                    cooldown //= 4
                elif self._last_plan[layer] >= 0:
                    cooldown *= 2
            if step - self._last_plan[layer] >= cooldown:
                eligible.append(layer)

        # Anti-starvation priority: once a hot layer has waited at least two
        # steady-state cooldowns since becoming hot or last planned, it preempts
        # fresher layers (oldest-waiting first), breaking remaining ties by load.
        def priority(layer: int) -> tuple[int, int, float, int]:
            ready_since = max(self._last_plan[layer], self._hot_since[layer])
            overdue = step - ready_since >= max(1, 2 * self.cooldown_steps)
            return (0 if overdue else 1, ready_since if overdue else 0, -scores[layer], layer)

        return sorted(eligible, key=priority)

    def mark_planned(self, layers, step: int) -> None:
        """Start each attempted layer's cooldown at the shared step."""
        if step < 0:
            raise ValueError("step must be non-negative")
        for layer in layers:
            if not 0 <= layer < self.num_layers:
                raise ValueError("layer index out of range")
            self._last_plan[layer] = step


class CopyFeedback:
    """Gate new copy batches using latency at comparable offered load."""

    def __init__(self, max_slots: int):
        self.max_slots = max(1, max_slots)
        self.feedback_cap = 1
        self.baseline = self.comparable_baseline = None
        self.baseline_load = self._idle_load = 0.0
        self.ratio = 1.0
        self._pauses = self.paused_steps = 0

    @staticmethod
    def _similar(load, reference):
        return reference > 0 and 0.9 * reference <= load <= 1.1 * reference

    def observe(self, sample_ms, smoothed_ms, load, idle):
        # A sample may describe the previous step. Require consecutive idle
        # observations at the new load before learning its clean latency.
        if idle and self._similar(load, self._idle_load):
            if self._similar(load, self.baseline_load):
                self.baseline = 0.95 * self.baseline + 0.05 * sample_ms
            else:
                self.baseline, self.baseline_load = sample_ms, load
        self._idle_load = load if idle else 0.0
        self.comparable_baseline = self.baseline if self._similar(load, self.baseline_load) else None
        self.ratio = smoothed_ms / self.comparable_baseline if self.comparable_baseline else None
        if self.ratio is None:
            return
        if self.ratio <= 1.05:
            self.feedback_cap = min(self.max_slots, self.feedback_cap + 1)
        elif 1.15 < self.ratio < 1.5:
            self.feedback_cap = max(1, self.feedback_cap // 2)

    def budget(self, bandwidth_cap):
        if self.ratio is not None and self.ratio >= 1.5:
            if self._pauses < 7:
                self._pauses += 1
                self.paused_steps += 1
                return 0
            self._pauses = 0
            return 1
        self._pauses = 0
        return min(bandwidth_cap, self.feedback_cap)


def adaptive_copy_budget(
    pending_slots: int,
    slot_bytes: int,
    recent_tpot_ms: float,
    bandwidth_bytes_per_s: float,
    imbalance: float,
    max_slots: int,
    *,
    baseline_tpot_ms: float | None = None,
    overlap_fraction: float = 0.25,
) -> int:
    """Size a copy batch from an overlap time allowance and measured bandwidth.

    A zero time or bandwidth sample means measurements are still unavailable.
    One slot starts measurement and keeps a live plan moving under pressure.
    """
    if pending_slots < 0 or max_slots < 0 or slot_bytes <= 0:
        raise ValueError("pending_slots and max_slots must be non-negative, and slot_bytes must be positive")
    if not math.isfinite(recent_tpot_ms) or recent_tpot_ms < 0:
        raise ValueError("recent_tpot_ms must be finite and non-negative")
    if not math.isfinite(bandwidth_bytes_per_s) or bandwidth_bytes_per_s < 0:
        raise ValueError("bandwidth_bytes_per_s must be finite and non-negative")
    if not math.isfinite(imbalance) or imbalance < 1:
        raise ValueError("imbalance must be finite and at least 1")
    if baseline_tpot_ms is not None and (not math.isfinite(baseline_tpot_ms) or baseline_tpot_ms <= 0):
        raise ValueError("baseline_tpot_ms must be finite and positive")
    if not 0 < overlap_fraction <= 1:
        raise ValueError("overlap_fraction must lie in (0, 1]")
    if pending_slots == 0:
        return 0
    if max_slots == 0:
        raise ValueError("pending copies require a positive batch cap")
    if recent_tpot_ms == 0 or bandwidth_bytes_per_s == 0:
        return 1

    # When recent TPOT degrades above baseline, scale the base window down by
    # (baseline / recent) so decode latency spikes throttle migration burst size.
    time_ms = recent_tpot_ms
    if baseline_tpot_ms is not None and recent_tpot_ms > baseline_tpot_ms:
        time_ms = baseline_tpot_ms * (baseline_tpot_ms / recent_tpot_ms)
    # Scale the overlap allowance between 50% (imbalance == 1.0) and 100%
    # (imbalance >= 1.5), convert time * bandwidth to slots, and keep >= 1 slot.
    pressure = min(1.0, (imbalance - 1) * 2)
    time_ms *= overlap_fraction * (0.5 + 0.5 * pressure)
    slots = time_ms / 1000 * bandwidth_bytes_per_s / slot_bytes
    return max(1, math.floor(min(pending_slots, max_slots, slots)))
