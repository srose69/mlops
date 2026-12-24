#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only WITH AdditionRef-Linking-Attribution-Exception
# Copyright (C) 2026 srose69. mlops; see NOTICE, LICENSE and LICENSE-EXCEPTION (additional terms).
# bench_fbla over every head dimension of the library, both formats, GQA 1 / 2 / 4 / 8 on 8 KV heads, decode contexts 16K .. 1M, and the prefill and chunk rows, under the
# same board settings as bench/run_bench.sh (needs sudo for nvidia-smi: power limit to its maximum, SM clock allowed up to its top, memory clock locked at its maximum; all
# restored on exit, also on Ctrl+C):
#   bench/sweep_heads.sh                        GPU 0, head dimensions 8 16 .. 256
#   GPU=1 bench/sweep_heads.sh                  another GPU
#   DIMS="64 128 192 256" bench/sweep_heads.sh  some of them
#   PHASES=small bench/sweep_heads.sh           only the quick rows (PHASES=heavy: only the long ones)
# Two phases: the small rows first, close together (0.5 s idle before a row: MLOPS_BENCH_COOL_SMALL_MS), then the heavy ones (1M-token decode, 64K / 256K prefill) with the
# default 1 s idle before every row (MLOPS_BENCH_COOL).
# One bench_fbla run a phase over all the dimensions (MLOPS_BENCH_HD): the console shows exactly what it prints (tee), a section "==== head dimension N" for each.
# Output files: out/sweep_<gpu>/<phase>.txt, clocks.csv (the board's telemetry every 250 ms), env.txt, and sweep.csv (one row per measurement).
set -u
cd "$(dirname "$0")/.."
GPU=${GPU:-0}
PACK_COOL=${PACK_COOL:-10}
DIMS=${DIMS:-$(seq 8 8 256)}
PHASES=${PHASES:-"small heavy"}
GEOM=${GEOM:-"8:1,8:2,8:4,8:8"}
BUILD_DIMS=${BUILD_DIMS:-"128 256"}  # the library's builds (the Makefile's DIMS): 128 holds 8 .. 128, 256 holds 136 .. 256
export MLOPS_BENCH_WARMUP=${MLOPS_BENCH_WARMUP:-4}

q() { nvidia-smi -i "$GPU" --query-gpu="$1" --format=csv,noheader,nounits | tr -d ' '; }
NAME=$(nvidia-smi -i "$GPU" --query-gpu=name --format=csv,noheader)
OUT=out/sweep_$(echo "$NAME" | tr ' ' '_')
rm -rf "$OUT" && mkdir -p "$OUT"

echo "== $NAME (GPU $GPU) -> $OUT; processes on the GPU (should be none):"
nvidia-smi -i "$GPU" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
make -s bench-bin DIMS="$BUILD_DIMS" GPU="$GPU" || exit 1

PL_OLD=$(q power.limit); PL_MAX=$(q power.max_limit); SM_MAX=$(q clocks.max.sm); MEM_MAX=$(q clocks.max.mem)
restore() {
  [ -n "${LOG:-}" ] && kill "$LOG" 2> /dev/null
  [ -n "${SUDO_USER:-}" ] && chown -R "$SUDO_USER" "$OUT" 2> /dev/null  # (run as root: the results belong to the user)
  sudo nvidia-smi -i "$GPU" -rgc > /dev/null
  sudo nvidia-smi -i "$GPU" -rmc > /dev/null 2>&1
  sudo nvidia-smi -i "$GPU" -pl "$PL_OLD" > /dev/null
  echo "restored: power limit $PL_OLD W, SM and memory clocks unlocked"
}
trap restore EXIT
sudo -v || exit 1
sudo nvidia-smi -i "$GPU" -pm 1 > /dev/null
sudo nvidia-smi -i "$GPU" -pl "$PL_MAX" > /dev/null && PL="$PL_MAX W (maximum; default $PL_OLD W)" || PL="$PL_OLD W"
LOCKS=""
sudo nvidia-smi -i "$GPU" -lgc "$SM_MAX,$SM_MAX" > /dev/null && LOCKS="SM clock allowed up to $SM_MAX MHz" || LOCKS="SM clock: GPU Boost"
if sudo nvidia-smi -i "$GPU" -lmc "$MEM_MAX,$MEM_MAX" > /dev/null 2>&1; then
  LOCKS="$LOCKS, memory clock locked at $MEM_MAX MHz"
else
  LOCKS="$LOCKS, memory clock not lockable"
  echo "!! memory clock lock not supported: check the memory clock in the logs"
fi

{
  echo "name=$NAME"
  echo "compute_cap=$(q compute_cap)"
  echo "memory=$(q memory.total) MiB"
  echo "driver=$(q driver_version)"
  echo "cuda=$(${CUDA_HOME:-/usr/local/cuda}/bin/nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')"
  echo "library=$(sed -n 's/^#define MLOPS_ATTENTION_VERSION "\(.*\)"/\1/p' include/mlops_attention.h)"
  echo "date=$(date +%Y-%m-%d)"
  echo "power_limit=$PL"
  echo "clock_lock=$LOCKS"
  echo "warmup=$MLOPS_BENCH_WARMUP x 2048^3 FP32"
  echo "row_cool_small=${MLOPS_BENCH_COOL_SMALL_MS:-500} ms, heavy=$(( ${MLOPS_BENCH_COOL:-1} * 1000 )) ms"
  echo "dims=$DIMS phases=$PHASES geometry=$GEOM"
  echo "cooling=${COOLING:-}"
  echo "notes=${NOTES:-}"
} > "$OUT/env.txt"

echo "== sweep (after ${PACK_COOL} s idle)"
sleep "$PACK_COOL"
nvidia-smi -i "$GPU" --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_event_reasons.active \
  --format=csv,noheader -lms 250 > "$OUT/clocks.csv" &
LOG=$!
HDS=$(echo $DIMS | tr ' ' ',')
for phase in $PHASES; do
  if [ "$phase" = small ]; then ctx=16384,131072; filter='N=16384|N=131072|ctx=0 |ctx=16384 '; cool_ms=${MLOPS_BENCH_COOL_SMALL_MS:-500}
  else ctx=1048576; filter='N=1048576|ctx=65536|ctx=262144'; cool_ms=$(( ${MLOPS_BENCH_COOL:-1} * 1000 )); fi
  CUDA_VISIBLE_DEVICES=$GPU MLOPS_BENCH_HD=$HDS MLOPS_BENCH_GEOM=$GEOM MLOPS_BENCH_CTX=$ctx MLOPS_BENCH_FILTER=$filter MLOPS_BENCH_COOL_MS=$cool_ms \
    ./out/bench_fbla 2>&1 | tee "$OUT/$phase.txt"
  [ "${PIPESTATUS[0]}" -eq 0 ] || echo "$phase FAILED (see $OUT/$phase.txt)"
done
kill $LOG; wait $LOG 2> /dev/null; LOG=

python3 - "$OUT" <<'PY'
import csv, glob, os, re, sys
out = sys.argv[1]
rows = []
for path in sorted(glob.glob(os.path.join(out, "*.txt"))):
    if os.path.basename(path) == "env.txt": continue
    hd = 128; sect = "decode"
    for line in open(path):
        m = re.match(r"==== head dimension (\d+)", line)
        if m: hd = int(m.group(1)); sect = "decode"; continue
        if line.startswith("prefill:"): sect = "prefill"; continue
        if line.startswith("prefill chunk"): sect = "chunk"; continue
        t = line.split()
        if len(t) < 6 or not re.match(r"^[34]\+[23]$", t[0]): continue
        try:
            if sect == "decode": rows.append([hd, sect, t[0], t[1], t[2], t[3], "", t[4] + " us", t[5] + " GB/s"])
            elif sect == "prefill": rows.append([hd, sect, t[0], t[1], t[2], t[3], t[4], t[5] + " ms", t[6] + " Gpairs/s"])
            else: rows.append([hd, sect, t[0], t[1], t[2], t[3], t[4], t[5] + " ms inputs / " + t[8] + " ms attn head / " + t[9] + " ms attn token", t[6] + " GB/s inputs, token vs head " + t[10]])
        except IndexError: pass
with open(os.path.join(out, "sweep.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["head_dim", "section", "format", "kv_heads", "gqa", "context", "chunk", "latency", "throughput"]); w.writerows(rows)
print(f"{out}/sweep.csv: {len(rows)} rows")
PY
