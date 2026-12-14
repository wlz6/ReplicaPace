#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode=${1:-cpu}
if (( $# )); then shift; fi
python_bin=${PYTHON:-python3}
output=${OUT_DIR:-results/optimization}
export TMPDIR="${TMPDIR:-$output/.tmp}"
mkdir -p "$output" "$TMPDIR"
launcher=("$python_bin" -m torch.distributed.run --standalone)

case "$mode" in
    cpu)
        read -r -a cpu_ep_sizes <<< "${CPU_EP_SIZES:-2 4 8}"
        "$python_bin" tests/test_planner.py
        "$python_bin" tests/test_policy.py
        "$python_bin" -m unittest discover -s tests -p test_versioned_controller.py
        "$python_bin" -m benchmarks.replay --ep-sizes "${cpu_ep_sizes[@]}" \
            --verify-determinism --out "$output/planner_replay.json" "$@"
        for ep in "${cpu_ep_sizes[@]}"; do
            "${launcher[@]}" --nproc-per-node="$ep" -m benchmarks.run_moe --backend gloo \
                --steps 24 --shift-at 12 --patterns burst --seeds 17 --layers 2 \
                --experts 16 --tokens 8 --hidden 32 --intermediate 32 --verify-every 1 \
                --out "$output/moe_gloo_ep${ep}.json"
        done
        ;;
    gpu)
        ep=${EP_SIZE:-2}
        "$python_bin" tests/test_moe_layer.py
        "$python_bin" tests/test_controller.py
        if (( ep > 1 )); then
            REPLICAPACE_TEST_CUDA_IPC=1 "$python_bin" -m unittest discover -s tests -p test_cuda_transport.py
            "${launcher[@]}" --nproc-per-node="$ep" tests/test_p2p.py
            "${launcher[@]}" --nproc-per-node="$ep" tests/test_p2p.py --rotate-device
        else
            "$python_bin" -m unittest discover -s tests -p test_cuda_transport.py
        fi
        "${launcher[@]}" --nproc-per-node="$ep" -m benchmarks.run_moe --backend nccl \
            --policies legacy deepseek cost live live-legacy live-fixed-schedule live-fixed-detection \
            --out "$output/moe_nccl_ep${ep}.json" "$@"
        ;;
    nsys)
        ep=${EP_SIZE:-1}
        "${NSYS:-nsys}" profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
            --output="$output/moe_ep${ep}" \
            "${launcher[@]}" --nproc-per-node="$ep" -m benchmarks.run_moe --backend nccl \
            --steps 32 --shift-at 16 --patterns burst --seeds 17 --verify-every 0 \
            --out "$output/moe_nsys_ep${ep}.json" "$@"
        ;;
    ncu)
        "${NCU:-ncu}" --target-processes all --nvtx --nvtx-include 'dispatch_compute_combine/' \
            --kernel-name 'regex:(gemm|bmm|gemv)' --launch-count 12 \
            --export "$output/moe_compute_ep1" \
            "${launcher[@]}" --nproc-per-node=1 -m benchmarks.run_moe --backend nccl \
            --steps 16 --shift-at 8 --patterns zipf --seeds 17 --policies legacy --verify-every 0 \
            --out "$output/moe_ncu_ep1.json" "$@"
        ;;
    *)
        printf 'Usage: %s [cpu|gpu|nsys|ncu] [benchmark arguments]\n' "$0" >&2
        exit 2
        ;;
esac
