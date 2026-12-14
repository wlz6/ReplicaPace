"""CPU checks for the shared detector and the migration budget."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from ReplicaPace.policy import AdaptiveLoadDetector, CopyFeedback, adaptive_copy_budget


def test_steady_traffic_ignores_volume_change():
    detector = AdaptiveLoadDetector(2, 1.35)
    slow = torch.tensor([[9.0, 1.0], [6.0, 4.0]])
    fast = slow * 10
    assert torch.equal(detector.observe(fast, slow), slow)


def test_shift_blends_fast_ema_with_hysteresis():
    detector = AdaptiveLoadDetector(1, 1.35)
    slow = torch.tensor([[100.0, 0.0]])
    fast = torch.tensor([[0.0, 100.0]])
    assert torch.equal(detector.observe(fast, slow), fast)
    fast = torch.tensor([[80.0, 20.0]])
    assert torch.allclose(detector.observe(fast, slow), torch.tensor([[84.0, 16.0]]))
    fast = torch.tensor([[95.0, 5.0]])
    assert torch.equal(detector.observe(fast, slow), slow)


def test_fast_ema_catches_a_new_hot_expert_earlier():
    adaptive = AdaptiveLoadDetector(1, 1.35)
    fixed = AdaptiveLoadDetector(1, 1.35, adaptive_mix=False)
    slow = fast = torch.tensor([[100.0, 0.0]])
    counts = torch.tensor([[0.0, 100.0]])
    first_change = {}
    for step in range(1, 25):
        fast = fast.lerp(counts, 0.65)
        slow = slow.lerp(counts, 0.04)
        for name, detector in (("adaptive", adaptive), ("fixed", fixed)):
            if detector.observe(fast, slow).argmax() == 1:
                first_change.setdefault(name, step)
    assert first_change == {"adaptive": 1, "fixed": 17}


def test_hot_exit_threshold_and_hysteresis_ablation():
    adaptive = AdaptiveLoadDetector(2, 1.4, 1.2)
    fixed = AdaptiveLoadDetector(2, 1.4, 1.2, hysteresis=False)
    for detector in (adaptive, fixed):
        assert detector.candidates(torch.tensor([1.5, 1.35]), 0) == [0]
    assert adaptive.candidates(torch.tensor([1.3, 1.35]), 1) == [0]
    assert fixed.candidates(torch.tensor([1.3, 1.35]), 1) == []
    assert adaptive.candidates(torch.tensor([1.19, 1.35]), 2) == []


def test_cooldown_backoff_and_urgent_retry():
    detector = AdaptiveLoadDetector(1, 1.35, cooldown_steps=8)
    fixed = AdaptiveLoadDetector(1, 1.35, cooldown_steps=8, adaptive_cooldown=False)
    imbalance = torch.tensor([1.8])
    slow = torch.tensor([[100.0, 0.0]])
    for policy in (detector, fixed):
        assert policy.candidates(imbalance, 0) == [0]
        policy.mark_planned([0], 0)
        policy.observe(slow, slow)
    assert detector.candidates(imbalance, 8) == []
    assert detector.candidates(imbalance, 16) == [0]
    assert fixed.candidates(imbalance, 8) == [0]
    for policy in (detector, fixed):
        policy.mark_planned([0], 16)
        policy.observe(slow.flip(-1), slow)
    assert detector.candidates(imbalance, 17) == []
    assert detector.candidates(imbalance, 18) == [0]
    assert fixed.candidates(imbalance, 18) == []


def test_overdue_hot_layer_moves_before_recently_served_layer():
    detector = AdaptiveLoadDetector(2, 1.35, cooldown_steps=2, adaptive_cooldown=False)
    scores = torch.tensor([2.0, 1.5])
    assert detector.candidates(scores, 0) == [0, 1]
    detector.mark_planned([0], 0)
    assert detector.candidates(scores, 2) == [0, 1]
    detector.mark_planned([0], 2)
    assert detector.candidates(scores, 4) == [1, 0]


def test_copy_budget_tracks_bandwidth_pressure_and_latency():
    params = dict(pending_slots=100, slot_bytes=1_000_000, recent_tpot_ms=4,
                  bandwidth_bytes_per_s=10e9, imbalance=1.5, max_slots=16,
                  baseline_tpot_ms=4)
    assert adaptive_copy_budget(**params) == 10
    assert adaptive_copy_budget(**(params | {"bandwidth_bytes_per_s": 5e9})) == 5
    assert adaptive_copy_budget(**(params | {"imbalance": 1})) == 5
    assert adaptive_copy_budget(**(params | {"recent_tpot_ms": 8})) == 5
    assert adaptive_copy_budget(**(params | {"pending_slots": 2})) == 2
    assert adaptive_copy_budget(**(params | {"max_slots": 3})) == 3


def test_copy_budget_bootstrap_and_progress_floor():
    assert adaptive_copy_budget(0, 2048, 0, 0, 1, 0) == 0
    assert adaptive_copy_budget(20, 2048, 0, 0, 1, 8) == 1
    assert adaptive_copy_budget(20, 1_000_000, 1, 1024, 1, 8) == 1


def test_feedback_thresholds_and_starvation_probe():
    feedback = CopyFeedback(8)
    for _ in range(8):
        feedback.observe(100, 100, 40, idle=True)
    assert feedback.feedback_cap == 8
    feedback.observe(105, 105, 40, idle=False)
    assert feedback.feedback_cap == 8
    feedback.observe(115, 115, 40, idle=False)
    assert feedback.feedback_cap == 8
    feedback.observe(116, 116, 40, idle=False)
    assert feedback.feedback_cap == 4
    assert feedback.budget(3) == 3
    feedback.observe(149, 149, 40, idle=False)
    assert feedback.feedback_cap == 2
    feedback.observe(150, 150, 40, idle=False)
    assert [feedback.budget(8) for _ in range(9)] == [0] * 7 + [1, 0]
    feedback.observe(105, 105, 40, idle=False)
    assert feedback.budget(8) == 3


def test_feedback_learns_only_consecutive_idle_samples_at_similar_load():
    feedback = CopyFeedback(8)
    feedback.observe(5, 5, 40, idle=True)
    assert feedback.baseline is None
    feedback.observe(5, 5, 41, idle=True)
    assert feedback.baseline == 5
    feedback.observe(20, 20, 41, idle=False)
    assert feedback.baseline == 5
    feedback.observe(10, 10, 80, idle=True)
    assert feedback.baseline == 5 and feedback.ratio is None
    feedback.observe(10, 10, 79, idle=True)
    assert feedback.baseline == 10 and feedback.ratio == 1


if __name__ == "__main__":
    tests = sorted((name, test) for name, test in globals().items() if name.startswith("test_"))
    for name, test in tests:
        test()
        print(f"PASS {name}")
    print(f"{len(tests)}/{len(tests)} passed")
