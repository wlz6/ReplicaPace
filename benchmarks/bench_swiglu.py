"""Compare per-token weight gathering and device pointer lists on one GPU."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from ReplicaPace.moe_layer import _cuda_swiglu
from .run_moe import swiglu


def capture(forward):
    for _ in range(5):
        forward()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    # Measure a warm forward independently of graph pools and first-use BLAS workspaces.
    forward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - initial
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = forward()
    graph.replay()
    return graph, output, peak


def measure(graph, iters=12):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def trial(tokens, hidden, intermediate, dtype):
    x = torch.randn(tokens, hidden, dtype=dtype, device="cuda")
    pool = torch.randn(16, 3, intermediate, hidden, dtype=dtype, device="cuda") * 0.02
    slots = torch.randint(len(pool), (tokens,), device="cuda")
    ref, expected, gathered = capture(lambda: swiglu(x, pool[slots]))
    opt, actual, indexed = capture(lambda: _cuda_swiglu(x, pool, slots))
    rtol, atol = (2e-4, 2e-5) if dtype == torch.float32 else (3e-2, 2e-3)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    samples = {"gather": [], "indexed": []}
    modes = [("gather", ref), ("indexed", opt)]
    for _ in range(6):
        for name, graph in modes:
            samples[name].append(measure(graph))
        modes.reverse()
    print(hidden, intermediate, dtype, tokens, *(round(median(v), 4) for v in samples.values()))
    return dict(tokens=tokens, hidden=hidden, intermediate=intermediate, dtype=str(dtype),
                peak_bytes=dict(gather=gathered, indexed=indexed), replay_ms=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/swiglu.json"))
    args = parser.parse_args()
    if _cuda_swiglu is None:
        parser.error("build the ReplicaPace CUDA extension first")
    torch.manual_seed(17)
    sizes = [(256, 256, torch.float32), (1024, 512, torch.float32)]
    if torch.cuda.get_device_capability()[0] >= 8:
        sizes.append((2048, 512, torch.bfloat16))
    print("hidden intermediate dtype tokens gather_ms indexed_ms")
    runs = [trial(t, *dims) for dims in sizes for t in (32, 128, 256)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                                         cuda=torch.version.cuda, runs=runs), indent=2) + "\n")
