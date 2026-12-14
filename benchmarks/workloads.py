"""Seeded token traffic shared by planner replay and distributed MoE runs."""

import argparse

import torch


PATTERNS = ("stable", "zipf", "burst", "periodic", "drift")


def add_traffic_arguments(parser: argparse.ArgumentParser) -> None:
    """Register CLI flags defining workload dimensions, skew, and traffic shifts."""
    parser.add_argument("--experts", type=int, default=32)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--redundant", type=int, default=2, help="slots per rank")
    parser.add_argument("--tokens", "--batch-size", type=int, default=32,
                        help="tokens per rank and step")
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--shift-at", type=int, default=48)
    parser.add_argument("--period", type=int, default=24)
    parser.add_argument("--alpha", type=float, default=1.35)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 31, 47])
    parser.add_argument("--patterns", choices=PATTERNS, nargs="+", default=list(PATTERNS))


def validate_traffic(args: argparse.Namespace, world: int) -> None:
    """Validate EP divisibility, positive workload sizes, and Zipf parameters."""
    if world < 1 or args.experts < 1 or args.experts % world:
        raise ValueError("experts must be positive and divisible by EP size")
    if min(args.layers, args.tokens, args.steps, args.period) < 1 or args.redundant < 0:
        raise ValueError("layers, tokens, steps and period must be positive and redundancy non-negative")
    if not 0 <= args.shift_at < args.steps or not 0 < args.alpha < float("inf"):
        raise ValueError("shift-at must occur within the run and alpha must be finite and positive")


def _pattern_shift(pattern: str, step: int, args: argparse.Namespace, stride: int) -> int:
    age = step - args.shift_at
    if age < 0:
        return 0
    if pattern == "burst":
        return stride if age < args.period else 0
    if pattern == "periodic":
        return (age // args.period + 1) * stride
    if pattern == "drift":
        return (age // max(1, args.period // stride) + 1) % args.experts
    return 0


def traffic(args: argparse.Namespace, world: int, pattern: str, seed: int):
    """Yield one [layer, origin rank, token] logical-expert ID tensor per step."""
    generator = torch.Generator().manual_seed(seed)
    index = torch.arange(args.experts)
    # Layer hot spots start at different experts. Consecutive hot experts can
    # share a base rank, so the test has a placement problem to solve.
    offsets = torch.randint(args.experts, (args.layers, 1), generator=generator)
    zipf = (index + 1).float().pow(-args.alpha)
    stable = 1 + 0.25 * (index < max(1, args.experts // 4)).float()
    stride = max(1, args.experts // world)
    profile = stable if pattern == "stable" else zipf
    for step in range(args.steps):
        shift = _pattern_shift(pattern, step, args, stride)
        weights = profile[(index - offsets - shift) % args.experts]
        routes = torch.multinomial(
            weights, world * args.tokens, replacement=True, generator=generator
        )
        yield routes.view(args.layers, world, args.tokens)


def count_experts(routes: torch.Tensor, experts: int) -> torch.Tensor:
    """Count per-layer logical expert occurrences across all tokens in ``routes``."""
    routes = routes.reshape(routes.shape[0], -1)
    counts = torch.zeros((routes.shape[0], experts), dtype=torch.float32)
    return counts.scatter_add_(1, routes, torch.ones_like(routes, dtype=counts.dtype))


def shifts(args: argparse.Namespace, pattern: str) -> list[int]:
    """Return step indices where the traffic pattern shifts its hot-expert distribution."""
    if pattern == "burst":
        return [step for step in (args.shift_at, args.shift_at + args.period) if step < args.steps]
    if pattern == "periodic":
        return list(range(args.shift_at, args.steps, args.period))
    if pattern == "drift":
        return [args.shift_at]
    return []


def recovery(imbalance: list[float], changes: list[int], target: float, window: int):
    """First sustained recovery before the next traffic change, or null."""
    result = []
    for start, end in zip(changes, changes[1:] + [len(imbalance)]):
        streak = 0
        recovered = None
        for step in range(start, end):
            streak = streak + 1 if imbalance[step] <= target else 0
            if streak == window:
                recovered = step - start - window + 1
                break
        result.append({"shift_step": start, "steps_to_recover": recovered})
    return result


def percentiles(samples: list[float]) -> dict[str, float] | None:
    """Return p50, p95, and p99 quantiles for ``samples``, or ``None`` if empty."""
    if not samples:
        return None
    values = torch.tensor(samples, dtype=torch.float64)
    return {
        key: values.quantile(q).item()
        for key, q in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99))
    }
