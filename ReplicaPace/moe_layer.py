"""MoE shard whose expert weights can be swapped under a live CUDA Graph.

A graph bakes kernel arguments, including weight pointers, at capture time. So
W_pool / log2phy / logcnt / cursor are allocated once and only ever mutated in
place; the captured forward reads a slot index from log2phy instead of closing
over a weight address.

One shard is **one MoE layer** of one rank, and its slot ids are rank-local, so
none of its tensors carry a layer dim. A whole model is a MoEStack of them; see
its docstring for how the layer gets folded into a pool slot id.
"""
from typing import List, Optional, Tuple

import torch

try:
    from replicapace_cuda import indexed_swiglu as _cuda_swiglu
except ImportError:
    _cuda_swiglu = None

GATE, UP, DOWN = 0, 1, 2


def indexed_swiglu(x, pool, slots):
    """Read weights by slot without materializing one expert matrix per token."""
    x = x.to(pool.dtype)
    if (x.is_cuda and _cuda_swiglu is not None and pool.is_contiguous()
            and not (x.requires_grad or pool.requires_grad)
            and (x.dtype == torch.float32 or
                 (x.dtype == torch.bfloat16 and torch.cuda.get_device_capability(x.device)[0] >= 8))):
        return _cuda_swiglu(x.contiguous(), pool, slots.long().contiguous())
    w = pool[slots]
    xv = x.unsqueeze(-1)
    gate = torch.bmm(w[:, GATE], xv)
    up = torch.bmm(w[:, UP], xv)
    act = torch.nn.functional.silu(gate) * up
    return torch.bmm(w[:, DOWN].transpose(1, 2), act).squeeze(-1)


class _PinnedGraphModule:
    """Shared fixed-address routing/weight state and CUDA Graph capture/replay."""

    def _init_pinned_state(self, experts: int, slots: int, hidden: int,
                           moe_inter: int, device: str, dtype: torch.dtype,
                           w_pool: torch.Tensor, log2phy: torch.Tensor,
                           logcnt: torch.Tensor, cursor: torch.Tensor) -> None:
        self.experts, self.slots = experts, slots
        self.hidden, self.moe_inter = hidden, moe_inter
        self.device, self.dtype = torch.device(device), dtype
        self.w_pool, self.log2phy, self.logcnt, self.cursor = (
            w_pool, log2phy, logcnt, cursor)
        self._base_ptrs = (self.w_pool.data_ptr(), self.log2phy.data_ptr(),
                           self.logcnt.data_ptr(), self.cursor.data_ptr())
        self.graph: Optional[torch.cuda.CUDAGraph] = None
        self.replays = 0
        self.captures = 0

    def forward(self, x: torch.Tensor, expert: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def assert_addresses_pinned(self) -> None:
        now = (self.w_pool.data_ptr(), self.log2phy.data_ptr(),
               self.logcnt.data_ptr(), self.cursor.data_ptr())
        assert now == self._base_ptrs, f"pinned tensor reallocated: {self._base_ptrs} -> {now}"

    def load_routing(self, log2phy: torch.Tensor, logcnt: torch.Tensor) -> None:
        assert log2phy.shape == self.log2phy.shape, (log2phy.shape, self.log2phy.shape)
        assert logcnt.shape == self.logcnt.shape, (logcnt.shape, self.logcnt.shape)
        self.log2phy.copy_(log2phy)
        self.logcnt.copy_(logcnt)
        self.assert_addresses_pinned()

    def capture(self, x: torch.Tensor, expert: torch.Tensor, warmup: int = 3
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.static_x = x.clone()
        self.static_expert = expert.clone().to(torch.int32)

        # Warm up off-stream so cuBLAS lazy init does not land inside the capture.
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup):
                self.forward(self.static_x, self.static_expert)
        torch.cuda.current_stream().wait_stream(s)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_y = self.forward(self.static_x, self.static_expert)
        self.captures += 1
        self.assert_addresses_pinned()
        return self.static_x, self.static_y

    def replay(self) -> torch.Tensor:
        assert self.graph is not None, "capture() first"
        self.graph.replay()
        self.replays += 1
        return self.static_y


class GraphSafeMoEShard(_PinnedGraphModule):
    def __init__(self, experts: int = 256, slots: int = 36, hidden: int = 2048,
                 moe_inter: int = 512, max_replicas: int = 8,
                 device: str = "cuda", dtype: torch.dtype = torch.bfloat16,
                 views: Optional[Tuple[torch.Tensor, ...]] = None):
        """views = (w_pool [slots, 3, moe_inter, hidden], log2phy [E, C],
        logcnt [E], cursor [E]) carved out of a MoEStack's tensors; allocated
        here when absent."""
        if views is None:
            # [slots, 3, moe_inter, hidden], the 3 being gate / up / down
            w_pool = torch.zeros(slots, 3, moe_inter, hidden, device=device, dtype=dtype)
            # [experts, max_replicas] expert -> its slots in this pool, -1 padded
            log2phy = torch.full((experts, max_replicas), -1, dtype=torch.int32, device=device)
            logcnt = torch.zeros(experts, dtype=torch.int32, device=device)   # [experts]
            # [experts] per-expert round-robin offset; on-device or it would be
            # folded into the graph
            cursor = torch.zeros(experts, dtype=torch.int64, device=device)
        else:
            w_pool, log2phy, logcnt, cursor = views

        self._init_pinned_state(experts, slots, hidden, moe_inter, device, dtype,
                                w_pool, log2phy, logcnt, cursor)
        self.transfer_stream = torch.cuda.Stream(device=device)

    def load_expert(self, slot: int, w: torch.Tensor) -> None:
        assert w.shape == (3, self.moe_inter, self.hidden), w.shape
        self.w_pool[slot].copy_(w)

    def _route(self, expert: torch.Tensor) -> torch.Tensor:
        """expert [T] -> slot [T].

        Replica k = (cursor[e] + rank) % logcnt[e], where rank counts how many
        earlier tokens in this batch hit the same expert. rank spreads the batch
        across replicas; cursor carries the leftover across steps. Computed rather
        than accumulated, since every token is routed in parallel.
        """
        e = expert.long()
        if self.log2phy.size(1) == 1:  # Pinned-Base never duplicates within a rank.
            return self.log2phy[e, 0].long()
        if e.numel() <= 64:
            # At most 4 KiB of comparisons, fewer launches than sorting.
            rank = (e[:, None] == e).tril(-1).sum(1)
        else:
            # Invert the stable permutation, then subtract each group's start.
            order = e.argsort(stable=True)
            totals = torch.zeros_like(self.cursor).scatter_add_(0, e, torch.ones_like(e))
            starts = totals.cumsum(0) - totals
            pos = torch.arange(e.numel(), device=e.device)
            rank = torch.empty_like(e).scatter_(0, order, pos) - starts[e]
        cnt = self.logcnt[e].long()
        k = (self.cursor[e] + rank) % cnt.clamp(min=1)
        return self.log2phy[e, k].long()

    def advance_cursor(self, expert: torch.Tensor) -> None:
        """Move each expert's offset past the tokens it just served."""
        e = expert.long()
        self.cursor.index_add_(0, e, torch.ones_like(e))

    def forward(self, x: torch.Tensor, expert: torch.Tensor) -> torch.Tensor:
        """x [T, hidden], expert [T] -> [T, hidden]. SwiGLU, one expert per token."""
        return indexed_swiglu(x, self.w_pool, self._route(expert))

    def stage_expert_async(self, slot: int, w: torch.Tensor) -> torch.cuda.Event:
        """Copy into `slot` on transfer_stream. Safe to overlap replay() while the
        slot is unreachable from log2phy."""
        assert w.shape == (3, self.moe_inter, self.hidden), w.shape
        self.transfer_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.transfer_stream):
            self.w_pool[slot].copy_(w, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self.transfer_stream)
        return ev

    def commit_routing(self, expert: int, slot: int, replica: int = 0,
                       new_logcnt: Optional[int] = None) -> None:
        self.log2phy[expert, replica] = slot
        if new_logcnt is not None:
            self.logcnt[expert] = new_logcnt
        self.assert_addresses_pinned()

    def set_cursor(self, value: int, expert: Optional[int] = None) -> None:
        if expert is None:
            self.cursor.fill_(value)
        else:
            self.cursor[expert] = value


class MoEStack(_PinnedGraphModule):
    """num_layers shards of one rank, over one weight pool and one routing
    table, captured as a single graph.

    w_pool   [L * slots, 3, moe_inter, hidden]; layer l owns [l*slots, (l+1)*slots)
    log2phy  [L, experts, max_replicas] slot ids, layer-local and -1 padded
    logcnt   [L, experts]
    cursor   [L, experts]

    Two slot id spaces meet here. The tables stay layer-local, because a shard
    indexes its own pool view; a migration addresses the whole pool and so
    carries the layer:

        pool_slot = layer * slots + layer_local_slot

    That split is why P2PSwapper needs no layer dim and the commit kernel still
    sees one contiguous table.
    """

    def __init__(self, num_layers: int, experts: int = 256, slots: int = 36,
                 hidden: int = 2048, moe_inter: int = 512, max_replicas: int = 8,
                 device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        self.num_layers = num_layers
        w_pool = torch.zeros(num_layers * slots, 3, moe_inter, hidden,
                             device=device, dtype=dtype)
        log2phy = torch.full((num_layers, experts, max_replicas), -1,
                             dtype=torch.int32, device=device)
        logcnt = torch.zeros(num_layers, experts, dtype=torch.int32, device=device)
        cursor = torch.zeros(num_layers, experts, dtype=torch.int64, device=device)
        self._init_pinned_state(experts, slots, hidden, moe_inter, device, dtype,
                                w_pool, log2phy, logcnt, cursor)
        self.layers: List[GraphSafeMoEShard] = [
            GraphSafeMoEShard(experts, slots, hidden, moe_inter, max_replicas,
                              device, dtype,
                              views=(self.w_pool[l * slots:(l + 1) * slots],
                                     self.log2phy[l], self.logcnt[l], self.cursor[l]))
            for l in range(num_layers)]

    def forward(self, x: torch.Tensor, expert: torch.Tensor) -> torch.Tensor:
        """x [T, hidden], expert [L, T] -> [T, hidden]; layers chained, each
        routing its own tokens."""
        for l, sh in enumerate(self.layers):
            x = sh.forward(x, expert[l])
        return x

    def load_expert(self, pool_slot: int, w: torch.Tensor) -> None:
        assert w.shape == (3, self.moe_inter, self.hidden), w.shape
        self.w_pool[pool_slot].copy_(w)
