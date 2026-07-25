#!/usr/bin/env bash
set -euo pipefail

# Run the precision matrix on an ARM host (Raspberry Pi, ARM64 Linux server, Apple Silicon)
# with an explicit thread budget, and record the platform facts that make an
# x86-vs-ARM comparison meaningful.

CHECKPOINT="${CHECKPOINT:-artifacts/model.pt}"
ONNX_PATH="${ONNX_PATH:-artifacts/model.onnx}"
FP16_ONNX="${FP16_ONNX:-artifacts/model.fp16.onnx}"
INT8_DYNAMIC_ONNX="${INT8_DYNAMIC_ONNX:-artifacts/model.int8.onnx}"
INT8_STATIC_ONNX="${INT8_STATIC_ONNX:-artifacts/model.int8.static.onnx}"

PRECISIONS="${PRECISIONS:-fp32,fp16,int8-dynamic,int8-static}"
BACKENDS="${BACKENDS:-ort}"
DEVICES="${DEVICES:-cpu}"
MODE="${MODE:-core}"
BATCH_SIZE="${BATCH_SIZE:-1}"
WARMUP="${WARMUP:-50}"
ITERS="${ITERS:-500}"
VAL_SAMPLES="${VAL_SAMPLES:-1024}"
DATA_DIR="${DATA_DIR:-artifacts/data}"

THREADS="${THREADS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"
CPU_LIST="${CPU_LIST:-}"

MATRIX_JSON="${MATRIX_JSON:-artifacts/precision_matrix_arm.json}"
MATRIX_MD="${MATRIX_MD:-reports/precision_matrix_arm.md}"
REPORT_MD="${REPORT_MD:-reports/accuracy_vs_latency_arm.md}"
REPORT_PNG="${REPORT_PNG:-reports/accuracy_vs_latency_arm.png}"
MAX_ACCURACY_DROP="${MAX_ACCURACY_DROP:-1.0}"
GATE="${GATE:-1}"

ARCH="$(uname -m)"
KERNEL="$(uname -sr)"

echo "== ARM environment =="
echo "arch:    ${ARCH}"
echo "kernel:  ${KERNEL}"
case "${ARCH}" in
  aarch64|arm64|armv7l|armv8l)
    echo "arm:     yes"
    ;;
  *)
    echo "arm:     no (this script still runs, results are labelled with the real arch)"
    ;;
esac

if [ -r /proc/cpuinfo ]; then
  echo "cpu:     $(grep -m1 -E '^(model name|Model|Hardware)' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//')"
  echo "cores:   $(grep -c '^processor' /proc/cpuinfo)"
elif command -v sysctl >/dev/null 2>&1; then
  echo "cpu:     $(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
  echo "cores:   $(sysctl -n hw.logicalcpu 2>/dev/null || echo unknown)"
fi

echo "== thermal / throttling state =="
if [ -r /sys/class/thermal/thermal_zone0/temp ]; then
  for zone in /sys/class/thermal/thermal_zone*/temp; do
    [ -r "$zone" ] || continue
    echo "thermal: ${zone} = $(awk '{printf "%.1f C", $1/1000}' "$zone")"
  done
else
  echo "thermal: no /sys/class/thermal readings on this host"
fi

if command -v vcgencmd >/dev/null 2>&1; then
  # Raspberry Pi: non-zero throttled flags mean the numbers below are not comparable.
  echo "rpi:     $(vcgencmd get_throttled 2>/dev/null || echo unavailable)"
  echo "rpi:     $(vcgencmd measure_temp 2>/dev/null || echo unavailable)"
fi

if [ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]; then
  echo "gov:     $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
  echo "         set it to 'performance' before recording a baseline"
fi

echo "== thread budget =="
echo "threads: ${THREADS}"
export OMP_NUM_THREADS="${THREADS}"
export ORT_NUM_THREADS="${THREADS}"
export MKL_NUM_THREADS="${THREADS}"
export OPENBLAS_NUM_THREADS="${THREADS}"

RUNNER=(python)
if [ -n "${CPU_LIST}" ] && command -v taskset >/dev/null 2>&1; then
  echo "affinity: taskset -c ${CPU_LIST}"
  RUNNER=(taskset -c "${CPU_LIST}" python)
elif [ -n "${CPU_LIST}" ]; then
  echo "affinity: taskset not available, CPU_LIST=${CPU_LIST} ignored"
fi

echo "== precision matrix =="
"${RUNNER[@]}" src/precision_matrix.py \
  --checkpoint "$CHECKPOINT" \
  --fp32-onnx "$ONNX_PATH" \
  --fp16-onnx "$FP16_ONNX" \
  --int8-dynamic-onnx "$INT8_DYNAMIC_ONNX" \
  --int8-static-onnx "$INT8_STATIC_ONNX" \
  --precisions "$PRECISIONS" \
  --backends "$BACKENDS" \
  --devices "$DEVICES" \
  --mode "$MODE" \
  --batch-size "$BATCH_SIZE" \
  --warmup "$WARMUP" \
  --iters "$ITERS" \
  --data-dir "$DATA_DIR" \
  --val-samples "$VAL_SAMPLES" \
  --out "$MATRIX_JSON" \
  --out-md "$MATRIX_MD"

echo "== accuracy vs latency report =="
GATE_FLAG="--gate"
if [ "$GATE" != "1" ]; then
  GATE_FLAG="--no-gate"
fi

"${RUNNER[@]}" src/pareto_report.py \
  --matrix "$MATRIX_JSON" \
  --out "$REPORT_MD" \
  --png "$REPORT_PNG" \
  --max-accuracy-drop "$MAX_ACCURACY_DROP" \
  "$GATE_FLAG"

echo "Wrote:"
echo "  matrix json: $MATRIX_JSON"
echo "  matrix md:   $MATRIX_MD"
echo "  report:      $REPORT_MD"
echo
echo "To compare against an x86 run of the same config:"
echo "  python src/compare_bench_json.py --reference artifacts/bench_x86.json --candidate <arm bench json> --out artifacts/x86_vs_arm_compare.json"
