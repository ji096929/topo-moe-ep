#!/usr/bin/env bash
set -u
OUT_CSV="/root/autodl-tmp/s4000_project/phase2_results/csv/mccl_proto_sweep.csv"
LOG_DIR="/root/autodl-tmp/s4000_project/phase2_results/logs"
SCRIPT="/root/autodl-tmp/s4000_project/phase2_results/scripts/b2_mccl_proto_sweep.py"
rm -f "$OUT_CSV"

run_case() {
  local topo="$1"
  local devs="$2"
  local nproc="$3"
  local tag="$4"
  local extra_env="$5"
  local port="$6"
  echo ">>> Running $topo | $tag (devs=$devs, env=$extra_env)"
  timeout 60 env MUSA_VISIBLE_DEVICES="$devs" \
    MCCL_BUFFSIZE=8388608 MCCL_MIN_NCHANNELS=28 MCCL_MAX_NCHANNELS=28 \
    $extra_env \
    torchrun --standalone --nproc_per_node="$nproc" --master_port="$port" \
    "$SCRIPT" --topo-group "$topo" --tag "$tag" --out-csv "$OUT_CSV" --sizes-mb 16 64 256
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "[WARN] Failed or timed out: $topo | $tag (rc=$rc)"
  fi
}

PORT=29610
for topo_spec in "W4_intra_switch:0,1,2,3:4" "W4_cross_switch:0,1,4,5:4" "W8_full_dual_switch:0,1,2,3,4,5,6,7:8"; do
  IFS=':' read -r topo devs nproc <<< "$topo_spec"
  run_case "$topo" "$devs" "$nproc" "default_BUFF8M_CH28" "" $((PORT++))
  run_case "$topo" "$devs" "$nproc" "PROTO=Simple_BUFF8M_CH28" "MCCL_PROTO=Simple" $((PORT++))
  run_case "$topo" "$devs" "$nproc" "PROTO=Simple_ALGO=Ring_BUFF8M_CH28" "MCCL_PROTO=Simple MCCL_ALGO=Ring" $((PORT++))
  run_case "$topo" "$devs" "$nproc" "PROTO=Simple_ALGO=Tree_BUFF8M_CH28" "MCCL_PROTO=Simple MCCL_ALGO=Tree" $((PORT++))
  run_case "$topo" "$devs" "$nproc" "PROTO=LL128_BUFF8M_CH28" "MCCL_PROTO=LL128" $((PORT++))
done

echo "=== Capturing MCCL_DEBUG=INFO logs (W4 intra-switch) ==="
for cfg in "default:" "Simple:MCCL_PROTO=Simple" "Simple_Ring:MCCL_PROTO=Simple MCCL_ALGO=Ring" "LL128:MCCL_PROTO=LL128"; do
  IFS=':' read -r cname cenv <<< "$cfg"
  timeout 45 env MUSA_VISIBLE_DEVICES=0,1,2,3 \
    MCCL_BUFFSIZE=8388608 MCCL_MIN_NCHANNELS=28 MCCL_MAX_NCHANNELS=28 \
    MCCL_DEBUG=INFO MCCL_DEBUG_SUBSYS=INIT,TUNING,COLL \
    $cenv \
    torchrun --standalone --nproc_per_node=4 --master_port=$((PORT++)) \
    "$SCRIPT" --topo-group W4_intra_switch --tag "debug_$cname" --out-csv /tmp/unused.csv --debug-only \
    > "$LOG_DIR/mccl_debug_${cname}.log" 2>&1 || true
  echo "Debug log $cname lines: $(wc -l < "$LOG_DIR/mccl_debug_${cname}.log")"
done

echo "=== GPU MEMORY CHECK ==="
mthreads-gmi --query-gpu=index,memory.used --format=csv,noheader
