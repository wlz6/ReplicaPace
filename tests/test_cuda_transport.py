"""Run native copy and routing tests on one GPU with unittest."""

import multiprocessing
import os
import unittest
from types import SimpleNamespace

import torch
import torch.distributed as dist

import replicapace_cuda as cuda
from ReplicaPace.controller import ReplicaPaceController
from ReplicaPace.p2p import P2PSwapper


def copy_mapped_view(handle, offset, device):
    """Import a real IPC allocation in a second process on the same GPU."""
    dst = torch.empty(2, 64, device=f"cuda:{device}", dtype=torch.float32)
    base = cuda.open_ipc_handle(handle, device)
    stream = torch.cuda.current_stream(device)
    try:
        cuda.copy_expert_runs(dst, [(0, device, base, 0, 2, offset, 7)], stream.cuda_stream)
        stream.synchronize()
        expected = torch.arange(64, 192, device=dst.device, dtype=dst.dtype).reshape_as(dst)
        if not torch.equal(dst, expected):
            raise AssertionError("IPC read did not honor the exported pool offset")
    finally:
        cuda.close_ipc_handle(base, device)


@unittest.skipUnless(torch.cuda.is_available(), "requires one CUDA device")
class CudaTransportTest(unittest.TestCase):
    def test_indexed_swiglu_repeated_slots_in_graph(self):
        from benchmarks.run_moe import swiglu

        torch.manual_seed(17)
        pool = torch.randn(5, 3, 47, 63, device="cuda") * 0.1
        x = torch.randn(65, 63, device="cuda")
        slots = torch.arange(len(x), device="cuda") % len(pool)
        empty = cuda.indexed_swiglu(x[:0], pool, slots[:0])
        self.assertEqual(empty.shape, x[:0].shape)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            cuda.indexed_swiglu(x, pool, slots)
            with torch.cuda.graph(graph, stream=stream):
                output = cuda.indexed_swiglu(x, pool, slots)
            for slot in (0, 4):
                slots[::2] = slot
                graph.replay()
                torch.testing.assert_close(output, swiglu(x, pool[slots]), rtol=2e-4, atol=2e-5)
        stream.synchronize()

    def setUp(self):
        self.pool = torch.arange(8 * 64, device="cuda", dtype=torch.float32).reshape(8, 64)
        self.swapper = P2PSwapper(self.pool, rank=0, world_size=1)
        self.swapper.exchange_handles()
        self.addCleanup(self.swapper.close)

    def test_copy_and_commit_under_one_graph(self):
        slots = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
        counts = torch.ones(2, device="cuda", dtype=torch.int32)
        addresses = (slots.data_ptr(), counts.data_ptr())
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            # Warm up indexing and arithmetic on the capture stream.
            self.pool.index_select(0, slots) * counts[:, None]
            with torch.cuda.graph(graph, stream=stream):
                output = self.pool.index_select(0, slots) * counts[:, None]
            graph.replay()
            before = output.clone()
            self.swapper.pull_into(self.pool, 4, 0, 2, n_slots=2)
            stream.wait_stream(self.swapper.stream)
            new_slots = torch.tensor([4, 5], device="cuda", dtype=torch.int32)
            self.swapper.commit(slots, new_slots, counts, counts.clone())
            graph.replay()
        stream.synchronize()
        self.assertTrue(torch.equal(before, self.pool[:2]))
        self.assertTrue(torch.equal(output, self.pool[2:4]))
        self.assertEqual(addresses, (slots.data_ptr(), counts.data_ptr()))

    def test_invalid_source_rejects_whole_native_batch(self):
        old = self.pool.clone()
        dev = self.pool.device.index
        base = self.pool.data_ptr()
        stream = torch.cuda.current_stream()
        runs = [(4, dev, base, 2, 1, 0, 8), (5, dev, base, 7, 2, 0, 8)]
        with self.assertRaisesRegex(RuntimeError, "overruns source"):
            cuda.copy_expert_runs(self.pool, runs, stream.cuda_stream)
        self.assertTrue(torch.equal(self.pool, old))

    def test_controller_publishes_selected_layers_under_one_graph(self):
        slots = torch.tensor([[[0, -1]]] * 3, device="cuda", dtype=torch.int32)
        counts = torch.ones((3, 1), device="cuda", dtype=torch.int32)
        shard = SimpleNamespace(log2phy=slots, logcnt=counts)
        addresses = (slots.data_ptr(), counts.data_ptr())
        offsets = torch.arange(0, 6, 2, device="cuda", dtype=torch.int32)
        routes = (torch.tensor([[[1, 0]]] * 3, dtype=torch.int32).pin_memory(),
                  torch.full((3, 1), 2, dtype=torch.int32).pin_memory())
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()

        def read_routes():
            weights = self.pool.index_select(0, offsets + slots[:, 0, 0])
            return weights * counts

        with torch.cuda.stream(stream), ReplicaPaceController(
            self.swapper, shard, num_layers=3, num_ranks=1, experts_per_rank=1,
            redundant_per_rank=1, progressive_commit=True,
        ) as controller:
            read_routes()
            with torch.cuda.graph(graph, stream=stream):
                output = read_routes()
            graph.replay()
            before = output.clone()
            controller._install(routes, layers=[0, 2])
            graph.replay()
        stream.synchronize()
        torch.testing.assert_close(before, self.pool[[0, 2, 4]])
        torch.testing.assert_close(output, torch.stack((self.pool[1] * 2, self.pool[2], self.pool[5] * 2)))
        self.assertEqual(addresses, (slots.data_ptr(), counts.data_ptr()))

    def test_close_drains_external_copy_stream(self):
        stream = torch.cuda.Stream()
        self.swapper.pull_into(self.pool, 4, 0, 2, n_slots=2, stream=stream)
        self.swapper.close()
        self.assertTrue(stream.query())
        self.assertTrue(torch.equal(self.pool[4:6], self.pool[2:4]))
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.swapper.pull_into(self.pool, 4, 0, 2)

    def test_copy_waits_for_previous_slot_reader(self):
        before = self.pool[4:6].clone()
        inference = torch.cuda.Stream()
        inference.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(inference):
            torch.cuda._sleep(5_000_000)
            old_read = self.pool[4:6].clone()
            self.swapper.pull_into(self.pool, 4, 0, 2, n_slots=2)
        self.swapper.drain()
        self.assertTrue(torch.equal(old_read, before))
        self.assertTrue(torch.equal(self.pool[4:6], self.pool[2:4]))

    @unittest.skipUnless(os.environ.get("REPLICAPACE_TEST_CUDA_IPC") == "1",
                         "set REPLICAPACE_TEST_CUDA_IPC=1 on a CUDA IPC host")
    def test_ipc_offsets_across_real_processes(self):
        torch.cuda.current_stream().synchronize()
        blob, offset = cuda.get_ipc_handle(self.pool[1:])
        self.assertGreaterEqual(offset, self.swapper.slot_bytes)
        process = multiprocessing.get_context("spawn").Process(
            target=copy_mapped_view, args=(blob, offset, self.pool.device.index))
        process.start()
        try:
            process.join(timeout=30)
            self.assertEqual(process.exitcode, 0)
        finally:
            if process.is_alive():
                process.terminate()
                process.join()
            process.close()

    def test_commit_checks_all_tensors(self):
        slots = torch.zeros(2, device="cuda", dtype=torch.int32)
        counts = slots.clone()
        with self.assertRaisesRegex(RuntimeError, "same CUDA device"):
            self.swapper.commit(slots, slots.cpu(), counts, counts.clone())
        with self.assertRaisesRegex(RuntimeError, "int32"):
            self.swapper.commit(slots, slots.clone(), counts, counts.long())

    def test_timed_batch_event(self):
        event = self.swapper.pull_batch([], timing=True)
        event.synchronize()
        self.assertTrue(event.query())
        self.assertGreaterEqual(self.swapper.batch_elapsed_ms(event), 0)

    def test_cuda_statistics_wait_for_snapshot_event(self):
        slots = torch.tensor([[[0], [1]]], device="cuda", dtype=torch.int32)
        counts = torch.ones((1, 2), device="cuda", dtype=torch.int32)
        shard = SimpleNamespace(log2phy=slots, logcnt=counts)
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
        try:
            with ReplicaPaceController(
                self.swapper, shard, num_ranks=1, experts_per_rank=2, redundant_per_rank=1,
                ema_decay=0, check_every=1, warmup_steps=0, group=dist.group.WORLD,
            ) as controller:
                sample = torch.tensor([[2.0, 5.0]], device="cuda")
                controller.on_step(sample)
                sample.mul_(3)
                controller.on_step(sample)
                self.assertEqual(controller.snapshot_version, 1)
                self.assertEqual(controller.stats.tolist(), [[2.0, 5.0]])
                controller.on_step(sample)
                self.assertEqual(controller.snapshot_version, 2)
                self.assertEqual(controller.stats.tolist(), [[6.0, 15.0]])
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
