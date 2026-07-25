#!/usr/bin/env bash
set -euo pipefail

# Full precision story:
# train/export (if needed) -> fp16 + int8 dynamic + int8 static -> precision matrix -> Pareto report

CHECKPOINT="${CHECKPOINT:-artifacts/model.pt}"
ONNX_PATH="${ONNX_PATH:-artifacts/model.onnx}"
FP16_ONNX="${FP16_ONNX:-artifacts/model.fp16.onnx}"
INT8_DYNAMIC_ONNX="${INT8_DYNAMIC_ONNX:-artifacts/model.int8.onnx}"
INT8_STATIC_ONNX="${INT8_STATIC_ONNX:-artifacts/model.int8.static.onnx}"
INT8_STATIC_MIXED_ONNX="${INT8_STATIC_MIXED_ONNX:-artifacts/model.int8.static.mixed.onnx}"

DATASET="${DATASET:-synthetic}"
DATA_DIR="${DATA_DIR:-artifacts/data}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-64}"

CALIB_SAMPLES="${CALIB_SAMPLES:-256}"
QUANT_FORMAT="${QUANT_FORMAT:-qdq}"
# Layers a sensitivity sweep flagged as quantization-sensitive for TinyCNN.
# Empty string disables the mixed-precision variant.
EXCLUDE_NODES="${EXCLUDE_NODES:-/conv1/Conv,/fc2/Gemm}"

BACKENDS="${BACKENDS:-ort}"
DEVICES="${DEVICES:-cpu}"
PRECISIONS="${PRECISIONS:-fp32,fp16,int8-dynamic,int8-static,int8-static-mixed}"
MODE="${MODE:-core}"
BENCH_BATCH_SIZE="${BENCH_BATCH_SIZE:-1}"
WARMUP="${WARMUP:-20}"
ITERS="${ITERS:-200}"
VAL_SAMPLES="${VAL_SAMPLES:-1024}"

MATRIX_JSON="${MATRIX_JSON:-artifacts/precision_matrix.json}"
MATRIX_MD="${MATRIX_MD:-reports/precision_matrix.md}"
REPORT_MD="${REPORT_MD:-reports/accuracy_vs_latency.md}"
REPORT_PNG="${REPORT_PNG:-reports/accuracy_vs_latency.png}"
MAX_ACCURACY_DROP="${MAX_ACCURACY_DROP:-1.0}"
GATE="${GATE:-1}"

if [ ! -f "$CHECKPOINT" ]; then
  echo "== train (no checkpoint at $CHECKPOINT) =="
  python src/train.py \
    --out "$CHECKPOINT" \
    --dataset "$DATASET" \
    --data-dir "$DATA_DIR" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE"
fi

if [ ! -f "$ONNX_PATH" ] || [ "$CHECKPOINT" -nt "$ONNX_PATH" ]; then
  echo "== export =="
  python src/export_onnx.py --checkpoint "$CHECKPOINT" --onnx "$ONNX_PATH"
  python src/parity_check.py --checkpoint "$CHECKPOINT" --onnx "$ONNX_PATH"
fi

echo "== fp16 =="
python src/quantize_fp16.py --in-onnx "$ONNX_PATH" --out-onnx "$FP16_ONNX" --keep-io-types || \
  echo "fp16 conversion failed; the matrix will record it as unavailable"

echo "== int8 dynamic =="
python src/quantize_onnx.py --in-onnx "$ONNX_PATH" --out-onnx "$INT8_DYNAMIC_ONNX" --per-channel

echo "== int8 static (calibrated) =="
python src/quantize_static.py \
  --in-onnx "$ONNX_PATH" \
  --out-onnx "$INT8_STATIC_ONNX" \
  --checkpoint "$CHECKPOINT" \
  --data-dir "$DATA_DIR" \
  --calib-samples "$CALIB_SAMPLES" \
  --quant-format "$QUANT_FORMAT" \
  --per-channel

if [ -n "$EXCLUDE_NODES" ]; then
  echo "== int8 static, mixed precision (FP32 for: $EXCLUDE_NODES) =="
  python src/quantize_static.py \
    --in-onnx "$ONNX_PATH" \
    --out-onnx "$INT8_STATIC_MIXED_ONNX" \
    --checkpoint "$CHECKPOINT" \
    --data-dir "$DATA_DIR" \
    --calib-samples "$CALIB_SAMPLES" \
    --quant-format "$QUANT_FORMAT" \
    --exclude-nodes "$EXCLUDE_NODES" \
    --per-channel
fi

echo "== precision matrix =="
python src/precision_matrix.py \
  --checkpoint "$CHECKPOINT" \
  --fp32-onnx "$ONNX_PATH" \
  --fp16-onnx "$FP16_ONNX" \
  --int8-dynamic-onnx "$INT8_DYNAMIC_ONNX" \
  --int8-static-onnx "$INT8_STATIC_ONNX" \
  --int8-static-mixed-onnx "$INT8_STATIC_MIXED_ONNX" \
  --precisions "$PRECISIONS" \
  --backends "$BACKENDS" \
  --devices "$DEVICES" \
  --mode "$MODE" \
  --batch-size "$BENCH_BATCH_SIZE" \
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

python src/pareto_report.py \
  --matrix "$MATRIX_JSON" \
  --out "$REPORT_MD" \
  --png "$REPORT_PNG" \
  --max-accuracy-drop "$MAX_ACCURACY_DROP" \
  "$GATE_FLAG"

echo "Wrote:"
echo "  matrix json: $MATRIX_JSON"
echo "  matrix md:   $MATRIX_MD"
echo "  report:      $REPORT_MD"
