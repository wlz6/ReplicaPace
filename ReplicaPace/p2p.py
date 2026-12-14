"""Single-node expert weight transfers over CUDA IPC."""

from threading import Lock
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

import replicapace_cuda as _C

from .planner import CopyTask


class P2PSwapper:
    """Pull peer weights into a fixed-address local pool.

    EP ranks must be on the same node and see each other's CUDA devices. Base
    weights served to other ranks stay immutable until every importer closes.
    Handle exchange and close are collective. Copy submission and routing
    commits use the inference owner's CUDA stream for ordering.
    """

    def __init__(self, pool: torch.Tensor, rank: int, world_size: int,
                 group: Optional[dist.ProcessGroup] = None):
        if (not pool.is_cuda or not pool.is_contiguous()
                or not pool.ndim or not pool.numel()):
            raise ValueError("pool must be a non-empty contiguous CUDA slot tensor")
        if not 0 <= rank < world_size:
            raise ValueError("rank is outside the EP group")
        self.pool = pool
        self.rank, self.world_size = rank, world_size
        self.group = group
        self.slot_bytes = pool.nbytes // pool.shape[0]
        self.stream = torch.cuda.Stream(device=pool.device)
        # rank -> (local CUDA ordinal, mapped allocation address, byte offset, slots)
        self._maps: Dict[int, Tuple[int, int, int, int]] = {}
        self._copy_streams = set()
        self._commit_streams = set()
        self._last_timing = None
        self._exchanged = False
        self._closed = False
        self._lock = Lock()

    @property
    def peers(self) -> List[int]:
        return list(self._maps)

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("swapper is closed")

    def _gather(self, local):
        gathered = [None] * self.world_size
        # NCCL object collectives use the calling thread's current CUDA device.
        with torch.cuda.device(self.pool.device):
            dist.all_gather_object(gathered, local, group=self.group)
        return gathered

    def _export_local_handle(self):
        """Drain the pool device, export its IPC handle, and gather rank metadata."""
        # Every importer may read immediately after exchange. Drain the
        # exporter once before advertising its initialized allocation.
        layout = (tuple(self.pool.shape), str(self.pool.dtype))
        uuids: List[bytes] = []
        error: Optional[RuntimeError] = None
        try:
            torch.cuda.synchronize(self.pool.device)
            uuids = [bytes(_C.device_uuid(i))
                     for i in range(torch.cuda.device_count())]
            blob, offset = _C.get_ipc_handle(self.pool)
            local = (uuids[self.pool.device.index], blob, offset, layout)
        except RuntimeError as exc:
            error = exc
            local = None
        gathered = self._gather(local)
        if any(entry is None for entry in gathered):
            if error is not None:
                raise error
            raise RuntimeError("CUDA IPC export failed on another EP rank")
        return uuids, layout, gathered

    def _import_peer_handles(self, uuids: Sequence[bytes], layout, gathered) -> None:
        """Validate peer layouts, pre-enable P2P, and map each peer's pool."""
        error: Optional[RuntimeError] = None
        try:
            devices = [entry[0] for entry in gathered]
            if len(set(devices)) != self.world_size:
                raise RuntimeError("each EP rank must use a distinct CUDA device")
            if any(entry[3] != layout for entry in gathered):
                raise RuntimeError("all EP ranks must export the same weight pool layout")
            local_dev = self.pool.device.index
            for peer, (uuid, blob, offset, _) in enumerate(gathered):
                if peer == self.rank:
                    continue
                if uuid not in uuids:
                    raise RuntimeError(f"EP rank {peer}'s CUDA device is not visible")
                device = uuids.index(uuid)
                if not torch.cuda.can_device_access_peer(local_dev, device):
                    raise RuntimeError(f"CUDA P2P access to EP rank {peer} is unavailable")
                # Pre-enable P2P before mapping so lazy driver page-table init does not stall the first copy.
                _C.enable_peer_access(local_dev, device)
                base = _C.open_ipc_handle(blob, local_dev)
                self._maps[peer] = (device, base, offset, self.pool.shape[0])
        except RuntimeError as exc:
            error = exc
        failures = self._gather(None if error is None else str(error))
        if any(message is not None for message in failures):
            self._close_mappings()
            self._barrier()
            if error is not None:
                raise error
            raise RuntimeError(f"CUDA IPC import failed: {failures}")

    def exchange_handles(self) -> None:
        with self._lock:
            self._require_open()
            if self._exchanged:
                raise RuntimeError("IPC handles have already been exchanged")
            if self.world_size == 1:
                self._exchanged = True
                return
            if (dist.get_rank(self.group) != self.rank
                    or dist.get_world_size(self.group) != self.world_size):
                raise ValueError("swapper rank and world size must match the EP group")
            uuids, layout, gathered = self._export_local_handle()
            self._import_peer_handles(uuids, layout, gathered)
            self._exchanged = True

    def _stream_for(self, stream: torch.cuda.Stream) -> torch.cuda.Stream:
        if stream.device != self.pool.device:
            raise ValueError("stream and weight pool must be on the same CUDA device")
        return stream

    def _copy(self, pool: torch.Tensor, runs: Sequence[Tuple[int, int, int, int]],
              stream: torch.cuda.Stream) -> None:
        mapped = []
        for dst, peer, src, count in runs:
            if peer not in self._maps:
                raise RuntimeError(f"EP rank {peer} has no mapped weight pool")
            device, base, offset, slots = self._maps[peer]
            mapped.append((dst, device, base, src, count, offset, slots))
        self._copy_streams.add(stream)
        pool.record_stream(stream)
        _C.copy_expert_runs(pool, mapped, stream.cuda_stream)

    def pull(self, dst_slot: int, src_rank: int, src_slot: int, n_slots: int = 1,
             stream: Optional[torch.cuda.Stream] = None) -> None:
        """Pull consecutive slots from a peer into the local weight pool."""
        self.pull_into(self.pool, dst_slot, src_rank, src_slot, n_slots, stream)

    def pull_into(self, pool: torch.Tensor, dst_slot: int, src_rank: int,
                  src_slot: int, n_slots: int = 1,
                  stream: Optional[torch.cuda.Stream] = None) -> None:
        """Pull weights into a compatible staging buffer on the local GPU.

        A local source is supported for staging full reshuffles. Local source
        and target slices must be disjoint.
        """
        with self._lock:
            self._require_open()
            s = self._stream_for(stream or self.stream)
            if (pool.device != self.pool.device or pool.dtype != self.pool.dtype
                    or pool.shape[1:] != self.pool.shape[1:]
                    or not pool.is_contiguous() or not pool.ndim or not pool.numel()):
                raise ValueError("destination pool must match the local weight slot format")
            current = torch.cuda.current_stream(self.pool.device)
            if s != current:
                s.wait_stream(current)
            if src_rank != self.rank:
                self._copy(pool, [(dst_slot, src_rank, src_slot, n_slots)], s)
                return

            self._copy_streams.add(s)
            pool.record_stream(s)
            self.pool.record_stream(s)
            run = (dst_slot, self.pool.device.index, self.pool.data_ptr(),
                   src_slot, n_slots, 0, len(self.pool))
            _C.copy_expert_runs(pool, [run], s.cuda_stream)

    @staticmethod
    def _coalesce(tasks: Sequence[Tuple[int, int, int]]
                  ) -> List[Tuple[int, int, int, int]]:
        """Merge contiguous source and destination ranges for the same peer."""
        # Legacy throughput probes intentionally overwrite scratch slots
        # multiple times. Preserve write order in such batches.
        if len({dst for dst, _, _ in tasks}) != len(tasks):
            return [(dst, rk, src, 1) for dst, rk, src in tasks]
        out: List[Tuple[int, int, int, int]] = []
        for dst, rk, src in sorted(tasks, key=lambda t: (t[1], t[2], t[0])):
            if out:
                pdst, prk, psrc, count = out[-1]
                if rk == prk and src == psrc + count and dst == pdst + count:
                    out[-1] = (pdst, prk, psrc, count + 1)
                    continue
            out.append((dst, rk, src, 1))
        return out

    def pull_batch(self, tasks: Sequence[Tuple[int, int, int]],
                   stream: Optional[torch.cuda.Stream] = None, *,
                   timing: bool = False) -> torch.cuda.Event:
        """Queue a batch after routing retraction and previous inference work."""
        with self._lock:
            self._require_open()
            s = self._stream_for(stream or self.stream)
            current = torch.cuda.current_stream(self.pool.device)
            if s != current:
                s.wait_stream(current)
            start = torch.cuda.Event(enable_timing=True) if timing else None
            if start is not None:
                start.record(s)
            self._copy(self.pool, self._coalesce(tasks), s)
            done = torch.cuda.Event(enable_timing=timing)
            done.record(s)
            self._last_timing = (start, done) if timing else None
            return done

    def batch_elapsed_ms(self, event: torch.cuda.Event) -> float:
        """Read the most recent timed batch after its completion event is ready."""
        with self._lock:
            if self._last_timing is None or self._last_timing[1] is not event:
                raise ValueError("event is not for the most recent timed copy batch")
            start, done = self._last_timing
            return start.elapsed_time(done)

    def local_tasks(self, copy_tasks: Sequence[CopyTask], slots_per_layer: int
                    ) -> List[Tuple[int, int, int]]:
        """Fold layer-local slot indices into pool-wide addresses for this rank."""
        out = []
        for layer, src_rank, src_slot, dst_rank, dst_slot, _ in copy_tasks:
            if dst_rank != self.rank:
                continue
            if src_rank == dst_rank:
                raise AssertionError(f"self-copy in task {(layer, src_rank, dst_rank)}")
            if (layer < 0 or not 0 <= src_slot < slots_per_layer
                    or not 0 <= dst_slot < slots_per_layer):
                raise ValueError("copy task has an invalid layer-local slot")
            offset = layer * slots_per_layer
            out.append((offset + dst_slot, src_rank, offset + src_slot))
        return out

    def commit(self, log2phy: torch.Tensor, new_log2phy: torch.Tensor,
               logcnt: torch.Tensor, new_logcnt: torch.Tensor,
               stream: Optional[torch.cuda.Stream] = None) -> None:
        """Overwrite captured routing tables on the inference stream."""
        with self._lock:
            self._require_open()
            s = self._stream_for(stream or torch.cuda.current_stream(self.pool.device))
            if log2phy.device != self.pool.device:
                raise RuntimeError("routing tables and weight pool must share a CUDA device")
            _C.commit_routing_table(log2phy, new_log2phy, logcnt, new_logcnt, s.cuda_stream)
            self._commit_streams.add(s)
            for table in (log2phy, new_log2phy, logcnt, new_logcnt):
                table.record_stream(s)

    def _drain_copy_streams(self) -> None:
        for stream in self._copy_streams:
            stream.synchronize()
        self._copy_streams.clear()

    def drain(self) -> None:
        """Wait for queued copies before reuse or teardown."""
        with self._lock:
            self._drain_copy_streams()

    def _close_mappings(self) -> None:
        for peer in list(self._maps):
            _C.close_ipc_handle(self._maps[peer][1], self.pool.device.index)
            del self._maps[peer]

    def _barrier(self) -> None:
        with torch.cuda.device(self.pool.device):
            if dist.get_backend(self.group) == "nccl":
                dist.barrier(group=self.group, device_ids=[self.pool.device.index])
            else:
                dist.barrier(group=self.group)

    def close(self) -> None:
        """Drain transfers, unmap peers, and wait before exporters can free."""
        with self._lock:
            if self._closed:
                return
            self._drain_copy_streams()
            for stream in self._commit_streams:
                stream.synchronize()
            self._commit_streams.clear()
            self._close_mappings()
            if self._exchanged and self.world_size > 1:
                self._barrier()
            self._last_timing = None
            self._closed = True
