#!/usr/bin/env bash
set -euo pipefail
SCRIPT="/root/autodl-tmp/s4000_project/phase2_results/scripts/b2_qwen8b_train_verify.py"
JSONL="/root/autodl-tmp/s4000_project/phase2_results/csv/qwen8b_mccl_proto_runs.jsonl"
OUT_JSON="/root/autodl-tmp/s4000_project/phase2_results/csv/qwen8b_mccl_proto_comparison.json"
TRACE_DIR="/root/autodl-tmp/s4000_project/phase2_results/traces"
rm -f "$JSONL"

echo "=== [1/7] fsdp2 | pure_default_unconfigured ==="
torchrun --standalone --nproc_per_node=8 --master_port=29701 \
  "$SCRIPT" --mode fsdp2 --tag pure_default_unconfigured --steps 10 --warmup 3 --out-jsonl "$JSONL"

echo "=== [2/7] fsdp2 | default_BUFF8M_CH28 ==="
env MCCL_BUFFSIZE=8388608 MCCL_MIN_NCHANNELS=28 MCCL_MAX_NCHANNELS=28 \
  torchrun --standalone --nproc_per_node=8 --master_port=29702 \
  "$SCRIPT" --mode fsdp2 --tag default_BUFF8M_CH28 --steps 10 --warmup 3 --out-jsonl "$JSONL"

echo "=== [3/7] fsdp2 | PROTO=Simple_BUFF8M_CH28 ==="
env MCCL_PROTO=Simple MCCL_BUFFSIZE=8388608 MCCL_MIN_NCHANNELS=28 MCCL_MAX_NCHANNELS=28 \
  torchrun --standalone --nproc_per_node=8 --master_port=29703 \
  "$SCRIPT" --mode fsdp2 --tag "PROTO=Simple_BUFF8M_CH28" --steps 10 --warmup 3 --out-jsonl "$JSONL"

echo "=== [4/7] hsdp_2x4 | default_BUFF8M_CH28 ==="
env MCCL_BUFFSIZE=8388608 MCCL_MIN_NCHANNELS=28 MCCL_MAX_NCHANNELS=28 \
  torchrun --standalone --nproc_per_node=8 --master_port=29704 \
  "$SCRIPT" --mode hsdp_2x4 --tag default_BUFF8M_CH28 --steps 10 --warmup 3 --out-jsonl "$JSONL"

echo "=== [5/7] hsdp_2x4 | PROTO=Simple_BUFF8M_CH28 ==="
env MCCL_PROTO=Simple MCCL_BUFFSIZE=8388608 MCCL_MIN_NCHANNELS=28 MCCL_MAX_NCHANNELS=28 \
  torchrun --standalone --nproc_per_node=8 --master_port=29705 \
  "$SCRIPT" --mode hsdp_2x4 --tag "PROTO=Simple_BUFF8M_CH28" --steps 10 --warmup 3 --out-jsonl "$JSONL"

echo "=== [6/7] Perfetto Trace: fsdp2 | PROTO=Simple_BUFF8M_CH28 ==="
env MCCL_PROTO=Simple MCCL_BUFFSIZE=8388608 MCCL_MIN_NCHANNELS=28 MCCL_MAX_NCHANNELS=28 \
  torchrun --standalone --nproc_per_node=8 --master_port=29706 \
  "$SCRIPT" --mode fsdp2 --tag "PROTO=Simple_BUFF8M_CH28" --warmup 3 \
  --profile-trace "$TRACE_DIR/qwen8b_fsdp2_simple.json.gz" || true

echo "=== [7/7] Perfetto Trace: hsdp_2x4 | PROTO=Simple_BUFF8M_CH28 ==="
env MCCL_PROTO=Simple MCCL_BUFFSIZE=8388608 MCCL_MIN_NCHANNELS=28 MCCL_MAX_NCHANNELS=28 \
  torchrun --standalone --nproc_per_node=8 --master_port=29707 \
  "$SCRIPT" --mode hsdp_2x4 --tag "PROTO=Simple_BUFF8M_CH28" --warmup 3 \
  --profile-trace "$TRACE_DIR/qwen8b_hsdp2x4_simple.json.gz" || true

echo "=== Summarize + Trace Attribution ==="
python3 "$SCRIPT" --summarize --out-jsonl "$JSONL" --out-json "$OUT_JSON"

echo "=== GPU MEMORY CHECK ==="
mthreads-gmi --query-gpu=index,memory.used --format=csv,noheader
echo "=== B2_QWEN8B_ALL_DONE ==="
