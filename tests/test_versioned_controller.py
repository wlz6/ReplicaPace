"""Exercise the controller with live Gloo ranks and real shared-memory copies."""

import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ReplicaPace.controller import ReplicaPaceController, State, rank_local_tables
from ReplicaPace.planner import log2phy_from_phy2log, static_phy2log


class _CopyCompletion:
    def __init__(self, future, start):
        self.future = future
        self.start = start

    def query(self):
        if not self.future.done():
            return False
        self.future.result()
        return True


class SharedMemoryTransport:
    """Test transport for immutable pools shared between local CPU processes."""

    def __init__(self, rank, pools, shard, delay=0, fail_at=0, second_batch_gate=None):
        self.rank, self.world_size = rank, len(pools)
        self.pools, self.shard = pools, shard
        self.slot_bytes = pools[rank][0].nbytes
        self.delay, self.fail_at = delay, fail_at
        self.second_batch_gate = second_batch_gate
        self.batches = 0
        self.worker = ThreadPoolExecutor(max_workers=1)

    def local_tasks(self, tasks, spr):
        return [(layer * spr + dst, rank, layer * spr + src)
                for layer, rank, src, dest, dst, _ in tasks if dest == self.rank]

    def commit(self, live_l, new_l, live_c, new_c):
        live_l.copy_(new_l)
        live_c.copy_(new_c)

    def pull_batch(self, tasks, *, timing=False):
        self.batches += 1
        failure = self.batches == self.fail_at
        gate = self.second_batch_gate if self.batches == 2 else None
        assert all(dst % 3 == 2 for dst, _, _ in tasks)
        slots = self.shard.log2phy
        for dst, _, _ in tasks:
            assert not (slots[dst // 3] == dst % 3).any(), "overwriting a routable slot"

        def transfer():
            if gate is not None and not gate.wait(5):
                raise TimeoutError("first layer was not committed while the second batch was in flight")
            time.sleep(self.delay)
            for dst, rank, src in tasks:
                self.pools[self.rank][dst].copy_(self.pools[rank][src])
                if failure:
                    raise RuntimeError("injected failure after first slot write")
            return time.perf_counter()

        start = time.perf_counter()
        return _CopyCompletion(self.worker.submit(transfer), start)

    def batch_elapsed_ms(self, event):
        return (event.future.result() - event.start) * 1000

    def close(self):
        self.worker.shutdown()


def _rank_main(rank, world, rendezvous, pools, scenario):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", world_size=world,
                            rank=rank, timeout=timedelta(seconds=8))
    bitmap = scenario == "progressive-bitmap"
    layers, epr, red = pools.shape[1] // 3, 2, 1
    base = static_phy2log(layers, world, epr, red)
    _, inverse, _ = log2phy_from_phy2log(base, world * epr)
    l, c = rank_local_tables(inverse, rank, epr + red,
                             torch.empty((layers, world * epr, 1), dtype=torch.int32),
                             torch.empty((layers, world * epr), dtype=torch.int32))
    shard = SimpleNamespace(log2phy=l, logcnt=c)
    fail_at = {"copy": 1, "progressive-failure": 2}.get(scenario, 0) if rank == 1 else 0
    progressive = scenario.startswith("progressive")
    gate = threading.Event() if progressive and not bitmap and rank == 1 else None
    transport = SharedMemoryTransport(rank, pools, shard, delay=0.02 if rank == 1 and not bitmap else 0,
                                      fail_at=fail_at, second_batch_gate=gate)
    options = dict(threshold=1.1, ema_decay=0, warmup_steps=1, cooldown_steps=2,
                   check_every=2, group=dist.group.WORLD, timeout_s=8)
    if scenario == "adaptive":
        options.update(adaptive_schedule=True, adaptive_detection=True, ema_decay=0.9,
                       fast_ema_decay=0.3, max_copy_slots=2)
    if progressive:
        options.update(progressive_commit=True, adaptive_schedule=True,
                       contention_aware=True, warmup_steps=6, layers_per_step=1)
    if bitmap:
        options.update(check_every=8)
    if scenario == "timeout":
        options.update(timeout_s=0.5, check_every=1)
    if scenario == "config":
        options["check_every"] += rank
        try:
            with unittest.TestCase().assertRaisesRegex(ValueError, "initial EP configuration"):
                ReplicaPaceController(transport, shard, layers, world, epr, red, **options)
        finally:
            transport.close()
            dist.destroy_process_group()
        return
    controller = ReplicaPaceController(transport, shard, layers, world, epr, red, **options)
    if scenario == "timeout":
        try:
            if rank == 0:
                counts = torch.ones_like(c, dtype=torch.float32)
                controller.on_step(counts)
                with unittest.TestCase().assertRaisesRegex(RuntimeError, "EP coordination failed"):
                    controller.on_step(counts)
                assert controller.state is State.DISABLED
                assert torch.equal(controller.phy2log, base)
            else:
                time.sleep(1)
        finally:
            controller.close()
            transport.close()
            dist.destroy_process_group()
        return
    commits = []
    groups, withdrawals = [], set()
    routes = []
    try:
        for step in range(1, 121):
            counts = torch.ones((layers, world * epr)) * (rank + 1)
            if bitmap:
                counts[31, 0 if step <= 60 else 1] = 1000
                counts[33, 2 if step <= 60 else 3] = 2000
            elif rank == 0:
                counts[:, 0 if step <= 60 else 1] = 1000
            if progressive and not bitmap:
                counts[1] *= 2
            before = controller.phy2log
            timing = 3 if scenario == "adaptive" or progressive else None
            action = controller.on_step(counts, tpot_ms=timing)
            if controller.snapshot_version and scenario == "normal":
                assert controller.stats[0, -1].item() == world * (world + 1) // 2
            for layer, expert in c.nonzero(as_tuple=False).tolist():
                for slot in l[layer, expert, :c[layer, expert]].tolist():
                    assert pools[rank][layer * 3 + slot].eq(layer * 1000 + expert).all()
            if progressive and controller.state is State.COPYING:
                withdrawn = (controller.routing_phy2log != controller.phy2log).any(-1)
                withdrawn = withdrawn.nonzero().flatten().tolist()
                withdrawals.update(withdrawn)
            if progressive:
                routes.append(controller.routing_phy2log.tolist())
            if action == "commit":
                commits.append(step)
                assert controller.last_plan_id <= controller.snapshot_version
                assert controller.layout_version == len(commits)
                if progressive:
                    changed = (controller.phy2log != before).any(-1).nonzero().flatten().tolist()
                    groups.append((controller.last_plan_id, changed, step))
                    if len(commits) == 1 and gate is not None:
                        assert transport.batches == 2 and controller.event is not None
                        assert changed == [1]
                        gate.set()
                else:
                    with unittest.TestCase().assertRaises(RuntimeError):
                        controller._commit()
            if action == "disabled":
                assert torch.equal(controller.phy2log, base)
                assert controller.failure is not None
                break
            # Rank-dependent progress lets the test exercise readiness skew.
            time.sleep(0.001 * (rank + 1))
        if scenario in {"normal", "adaptive", "progressive", "progressive-bitmap"}:
            assert any(step <= 60 for step in commits), (rank, commits)
            assert any(step > 60 for step in commits), (rank, commits)
            assert controller.failure is None
            assert controller.state in {State.IDLE, State.PLANNING, State.COPYING}
            if rank:
                assert controller.migration_slots > 0
                assert controller.migration_ms > 0
            if bitmap:
                assert groups[0][1] == [31, 33], groups
                assert withdrawals == {31, 33}
            elif progressive:
                assert [changed for _, changed, _ in groups[:2]] == [[1], [0]], groups
                assert groups[0][0] == groups[1][0] and groups[0][2] < groups[1][2]
                assert withdrawals == {0, 1}
        else:
            assert controller.state is State.DISABLED
            assert len(commits) == int(scenario == "progressive-failure"), commits
        results = [None] * world
        controller.close()
        # Withdrawals are rank-local in the asymmetric case; every other field
        # must still match across ranks.
        shared = (commits, groups, step, controller.snapshot_version, routes)
        dist.all_gather_object(results, shared)
        assert all(item == results[0] for item in results), results
    finally:
        if gate is not None:
            gate.set()
        controller.close()
        transport.close()
        dist.destroy_process_group()


class _PlanDigestTransport:
    def __init__(self, rank):
        self.rank, self.world_size, self.slot_bytes = rank, 2, 32

    def local_tasks(self, tasks, slots_per_layer):
        return [(layer * slots_per_layer + dst, rank, layer * slots_per_layer + src)
                for layer, rank, src, dest, dst, _ in tasks if dest == self.rank]

    def commit(self, live_l, new_l, live_c, new_c):
        live_l.copy_(new_l)
        live_c.copy_(new_c)


class VersionedControllerTests(unittest.TestCase):
    def _cluster(self, world, scenario):
        layers = 34 if scenario == "progressive-bitmap" else 2
        pools = torch.full((world, layers * 3, 8), -1, dtype=torch.int32).share_memory_()
        for rank in range(world):
            for layer in range(layers):
                for slot in range(2):
                    pools[rank, layer * 3 + slot].fill_(layer * 1000 + rank * 2 + slot)
        with tempfile.TemporaryDirectory() as directory:
            mp.start_processes(_rank_main, args=(world, Path(directory) / "gloo", pools, scenario),
                               nprocs=world, start_method="spawn")

    def test_same_commit_step_with_delayed_rank(self):
        self._cluster(2, "normal")

    def test_ep4_uses_same_statistics_and_layout_version(self):
        self._cluster(4, "normal")

    def test_ep8_uses_same_statistics_and_layout_version(self):
        self._cluster(8, "normal")

    def test_failed_copy_disables_every_rank(self):
        self._cluster(2, "copy")

    def test_adaptive_policies_preserve_shared_commit_step(self):
        self._cluster(2, "adaptive")

    def test_progressive_commits_ready_layer_while_next_batch_is_in_flight(self):
        self._cluster(2, "progressive")

    def test_progressive_commits_multiple_bitmap_words_in_one_round(self):
        self._cluster(2, "progressive-bitmap")

    def test_plan_digest_ignores_rank_local_copy_counts(self):
        layers, experts_per_rank, redundant = 1, 2, 1
        base = static_phy2log(layers, 2, experts_per_rank, redundant)
        _, inverse, _ = log2phy_from_phy2log(base, 4)
        stats = torch.tensor([[1000.0, 1000.0, 1.0, 1.0]])
        plans = []
        for rank in range(2):
            routes, counts = rank_local_tables(
                inverse, rank, 3, torch.empty((1, 4, 1), dtype=torch.int32),
                torch.empty((1, 4), dtype=torch.int32))
            controller = ReplicaPaceController(
                _PlanDigestTransport(rank), SimpleNamespace(log2phy=routes, logcnt=counts),
                num_layers=layers, num_ranks=2, experts_per_rank=experts_per_rank,
                redundant_per_rank=redundant, progressive_commit=True)
            plans.append(controller._make_plan(1, 0, stats, base, [0]))
            controller.close()
        self.assertEqual(plans[0].digest, plans[1].digest)
        self.assertEqual((plans[0].layer_copy_ends[0], len(plans[0].tasks)), (0, 0))
        self.assertGreater(plans[1].layer_copy_ends[0], 0)
        self.assertEqual(len(plans[1].tasks), plans[1].layer_copy_ends[0])

    def test_failed_second_layer_retracts_previously_committed_replicas(self):
        self._cluster(2, "progressive-failure")

    def test_config_mismatch_is_rejected_before_copy(self):
        self._cluster(2, "config")

    def test_missing_collective_stops_migration(self):
        self._cluster(2, "timeout")


if __name__ == "__main__":
    unittest.main()
