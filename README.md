# Mini AI Deploy Pipeline

This project is a hands-on learning pipeline for model deployment:

`Train (PyTorch) -> Export (ONNX) -> Validate parity (PyTorch vs ONNX) -> Inference (ORT) -> Quantize (FP16 / INT8 dynamic / INT8 static) -> Benchmark (p50/p95) -> Precision matrix -> Accuracy-vs-latency Pareto report -> Regression + accuracy-budget gates`

## Why this repo exists

If you want to learn deployment, this gives you a minimal but complete path:

- Train a real model (not just random weights)
- Convert to ONNX
- Run with ONNX Runtime
- Measure latency with warmup and percentiles
- Compare PyTorch vs ONNX task accuracy
- Run benchmark sweeps across settings
- Compare FP32 vs INT8 dynamic quantized ONNX
- Build FP16, dynamic INT8, and calibrated static INT8 variants of the same model
- Score every precision on latency, model size, and task accuracy in one matrix
- Read the accuracy-vs-latency Pareto frontier instead of guessing
- Benchmark the same matrix on ARM/edge hardware with recorded platform metadata
- Enforce performance and accuracy policy in CI

## Project layout

```text
.
├── src/
│   ├── model.py              # TinyCNN
│   ├── backends/             # runtime abstraction (ort/trt/tvm)
│   ├── train.py              # synthetic or CIFAR-10 training + checkpoint save
│   ├── datasets.py           # dataset loaders/subsetting (synthetic/cifar10)
│   ├── export_onnx.py        # checkpoint -> ONNX
│   ├── parity_check.py       # numerical output check (PyTorch vs ONNX)
│   ├── accuracy_compare.py   # task accuracy comparison on same val set
│   ├── infer.py              # single inference call by backend
│   ├── infer_ort.py          # legacy ORT inference entrypoint
│   ├── benchmark.py          # p50/p90/p95/p99 + json output
│   ├── quantize_onnx.py      # dynamic INT8 quantization
│   ├── quantize_static.py    # calibration-based (static) INT8 quantization
│   ├── quantize_fp16.py      # FP16 conversion (onnxconverter-common or built-in fallback)
│   ├── precision_matrix.py   # precision x backend matrix: latency + size + accuracy
│   ├── pareto_report.py      # accuracy-vs-latency report, Pareto frontier, accuracy gate
│   ├── benchmark_compare.py  # fp32 vs int8 benchmark summary
│   ├── experiment_grid.py    # parameter sweeps
│   ├── telemetry.py          # jsonl telemetry logger
│   ├── parse_trtexec_log.py  # parse trtexec logs into bench.json schema
│   ├── compare_bench_json.py # compare two bench.json files (reference vs candidate)
│   └── gate_regression.py    # p95 threshold gate against baseline
├── deploy/jetson/            # Jetson/Orin scripts (power, engine build, benchmark, matrix)
├── deploy/arm/               # Raspberry Pi / ARM64 / Apple Silicon precision matrix run
│   ├── benchmark_arm.sh
│   └── README.md
├── ros2_node/                # ROS2 Python package + launch file
├── scripts/
│   └── run_pipeline.sh       # one-command local run
│   └── run_extended_pipeline.sh
│   └── run_real_data_pipeline.sh
│   └── run_precision_pipeline.sh
│   └── compare_x86_jetson.sh
├── tests/
│   ├── test_smoke.py
│   ├── test_backends.py
│   ├── test_compare_bench_json.py
│   ├── test_precision_matrix.py
│   └── test_pareto_report.py
├── reports/
│   ├── precision_matrix.md          # generated table
│   └── accuracy_vs_latency.md       # generated Pareto report
├── artifacts/
│   ├── baseline.json         # committed reference benchmark
│   ├── baseline_ci.json      # GitHub-hosted runner benchmark baseline
│   ├── baseline_real.json    # committed real-data reference benchmark
│   ├── baseline_jetson_ort.json
│   ├── baseline_trt.json
│   ├── precision_matrix.json # committed precision matrix from a real run
│   ├── telemetry/            # telemetry jsonl outputs
│   ├── model.pt              # generated
│   ├── model.onnx            # generated
│   ├── model.fp16.onnx       # generated
│   ├── model.int8.onnx       # generated (dynamic)
│   ├── model.int8.static.onnx# generated (static, calibrated)
│   └── bench.json            # generated
└── .github/workflows/ci.yml
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Two optional extras improve the precision workflow but nothing requires them; both are
imported lazily and degrade to a documented fallback:

```bash
pip install onnxconverter-common   # reference FP16 conversion instead of the built-in rewrite
pip install matplotlib             # PNG chart next to the ASCII scatter in the Pareto report
```

## Learn it step-by-step

### 1) Train a model and save checkpoint

```bash
python src/train.py --out artifacts/model.pt --epochs 3 --batch-size 64
```

Real data (CIFAR-10):

```bash
python src/train.py \
  --dataset cifar10 \
  --data-dir artifacts/data \
  --download \
  --train-samples 20000 \
  --val-samples 5000 \
  --epochs 3 \
  --out artifacts/model.pt
```

### 2) Export checkpoint to ONNX

```bash
python src/export_onnx.py --checkpoint artifacts/model.pt --onnx artifacts/model.onnx --opset 17
```

### 3) Check numerical parity

```bash
python src/parity_check.py --checkpoint artifacts/model.pt --onnx artifacts/model.onnx
```

If parity fails, fix export/inference differences before trusting benchmark numbers.

### 4) Run ONNX Runtime inference

```bash
python src/infer.py --backend ort --model artifacts/model.onnx --batch-size 1
```

### 5) Benchmark latency and save JSON

```bash
python src/benchmark.py --onnx artifacts/model.onnx --warmup 20 --iters 200 --out artifacts/bench.json
```

To include preprocessing + postprocessing in timing:

```bash
python src/benchmark.py --onnx artifacts/model.onnx --mode e2e --warmup 50 --iters 500 --out artifacts/bench.json
```

Backend switch examples:

```bash
python src/benchmark.py --backend ort --model artifacts/model.onnx --mode e2e --out artifacts/bench.json
python src/benchmark.py --backend tensorrt --model artifacts/model.onnx --device auto --precision fp16 --mode e2e --out artifacts/bench.json
```

### 6) Apply regression gate

```bash
python src/gate_regression.py --current artifacts/bench.json --baseline artifacts/baseline.json --threshold 1.05
```

Policy: fail if current `p95` is more than 5% slower than baseline.

### 7) Compare task accuracy (PyTorch vs ONNX)

```bash
python src/accuracy_compare.py --checkpoint artifacts/model.pt --onnx artifacts/model.onnx --val-samples 1024
```

### 8) Create INT8 ONNX and compare latency with FP32

```bash
python src/quantize_onnx.py --in-onnx artifacts/model.onnx --out-onnx artifacts/model.int8.onnx --per-channel
python src/benchmark_compare.py --fp32-onnx artifacts/model.onnx --int8-onnx artifacts/model.int8.onnx
```

### 9) Run benchmark sweeps

```bash
python src/experiment_grid.py --onnx artifacts/model.onnx --batch-sizes 1,4,8 --warmups 20,50 --iters-list 200,500 --out artifacts/experiments.json
```

### 10) Build FP16 and static INT8 variants

```bash
python src/quantize_fp16.py --in-onnx artifacts/model.onnx --out-onnx artifacts/model.fp16.onnx
python src/quantize_static.py \
  --in-onnx artifacts/model.onnx \
  --out-onnx artifacts/model.int8.static.onnx \
  --checkpoint artifacts/model.pt \
  --calib-samples 512 \
  --quant-format qdq \
  --per-channel
```

### 11) Score every precision in one matrix

```bash
python src/precision_matrix.py \
  --checkpoint artifacts/model.pt \
  --mode core --batch-size 1 --warmup 50 --iters 500 \
  --val-samples 2048 \
  --out artifacts/precision_matrix.json \
  --out-md reports/precision_matrix.md
```

### 12) Read the accuracy-vs-latency report and enforce the accuracy budget

```bash
python src/pareto_report.py \
  --matrix artifacts/precision_matrix.json \
  --out reports/accuracy_vs_latency.md \
  --max-accuracy-drop 1.0
```

Exits nonzero when any precision loses more than the budget in percentage points, so it
can be used as a CI gate next to the p95 latency gate.

## Run the whole precision pipeline with one command

```bash
source .venv/bin/activate
./scripts/run_precision_pipeline.sh
```

It trains and exports only if `artifacts/model.pt` or `artifacts/model.onnx` is missing or
stale, then builds every precision, runs the matrix, and writes the report.

Useful overrides:

```bash
# looser budget, or reporting only
MAX_ACCURACY_DROP=4.0 ./scripts/run_precision_pipeline.sh
GATE=0 ./scripts/run_precision_pipeline.sh

# QOperator instead of QDQ, more calibration data, longer benchmark
QUANT_FORMAT=qoperator CALIB_SAMPLES=1024 WARMUP=50 ITERS=500 ./scripts/run_precision_pipeline.sh

# skip the mixed-precision variant
EXCLUDE_NODES= ./scripts/run_precision_pipeline.sh
```

## Run whole pipeline with one command

```bash
source .venv/bin/activate
./scripts/run_pipeline.sh
```

## Run full extended learning pipeline

```bash
source .venv/bin/activate
./scripts/run_extended_pipeline.sh
```

The extended runner uses a relaxed gate by default (`GATE_THRESHOLD=1.20`) to avoid false failures from local timing jitter.
You can override it:

```bash
GATE_THRESHOLD=1.05 ./scripts/run_extended_pipeline.sh
```

## Run full pipeline on real data (CIFAR-10)

```bash
source .venv/bin/activate
./scripts/run_real_data_pipeline.sh
```

Useful overrides:

```bash
TRAIN_SAMPLES=50000 VAL_SAMPLES=10000 EPOCHS=5 BENCH_MODE=e2e GATE_THRESHOLD=1.20 ./scripts/run_real_data_pipeline.sh
```

Initialize/update the real-data baseline from current run:

```bash
UPDATE_BASELINE=1 ./scripts/run_real_data_pipeline.sh
```

## Telemetry output

Benchmark scripts can emit per-iteration telemetry JSONL:

```bash
python src/benchmark.py --backend ort --model artifacts/model.onnx --mode e2e --telemetry-jsonl artifacts/telemetry/bench.jsonl
```

Each row includes iteration latencies (`preprocess_ms`, `infer_ms`, `postprocess_ms`, `e2e_ms`), plus `fps`, `dropped_frames`, and `queue_depth`.

## Precision and quantization

Four precisions are produced from the same FP32 checkpoint, plus an optional
mixed-precision variant.

| Mode | Script | What it does | When to use it |
| --- | --- | --- | --- |
| FP32 | `export_onnx.py` | Reference graph. Everything else is scored against it. | Baseline, and the answer whenever the model is small enough that quantization overhead dominates. |
| FP16 | `quantize_fp16.py` | Halves weight storage. Weights and intermediate values become 16-bit floats; with `--keep-io-types` the graph still takes and returns FP32, with Cast nodes at the boundary. | GPU/NPU targets with real FP16 kernels (Jetson, most mobile DSP/NPU stacks). On a CPU with no FP16 kernels it mostly buys size, not speed. |
| INT8 dynamic | `quantize_onnx.py` | Weights are quantized offline; activation scales are computed at run time, per inference. No calibration data needed. | Fastest thing to try. Good for Gemm/MatMul-heavy models (transformers, MLPs). Per-inference scale computation is pure overhead for small convolutional models. |
| INT8 static | `quantize_static.py` | Weights *and* activations are quantized offline. Activation ranges come from running the FP32 graph over real calibration data. | The deployable option on fixed-point edge accelerators, which usually cannot compute scales at run time at all. |
| INT8 static, mixed | `quantize_static.py --exclude-nodes` | Same, with named layers left in FP32. | When a sensitivity sweep shows one or two layers carry most of the accuracy loss. |

### Static vs dynamic INT8, precisely

Both quantize weights the same way. The difference is activations.

- **Dynamic** looks at each activation tensor as it flows through, computes a scale and
  zero point on the spot, quantizes, does the INT8 op, dequantizes. Nothing is needed
  ahead of time, and the scale is always right for the data actually seen. The cost is
  that the range computation runs on every inference, on every tensor.
- **Static** needs the activation scales baked into the graph. To get them,
  `quantize_static.py` builds a `CalibrationDataReader` over the same validation dataset
  that `accuracy_compare.py` scores on (`src/datasets.py` -> `build_eval_dataset`), replays
  a few hundred real samples through the FP32 graph, and records the observed ranges.
  `--calib-samples` controls how many. Nothing is computed at run time, which is why
  fixed-point NPUs and DSPs require this form.

### Calibration method

`--calib-method` picks how the recorded ranges become scales:

- `minmax` (default) - use the observed min and max. Simple, sensitive to outliers.
- `entropy` - pick the clipping threshold that minimises KL divergence against the FP32
  distribution. Standard for activation-heavy vision models.
- `percentile` - clip at a percentile instead of the absolute max.

### Per-channel weights

`--per-channel` gives each output channel of a Conv/Gemm its own weight scale instead of
one scale for the whole tensor. Channels in a trained conv layer routinely differ in
magnitude by an order of magnitude, so a single shared scale wastes most of the INT8 range
on the loudest channel. Per-channel is nearly free at run time and is on in every script
here.

### QDQ vs QOperator

`--quant-format` chooses how quantization is written into the ONNX graph:

- **QDQ** (default) - the graph keeps its original operators and gets explicit
  `QuantizeLinear` / `DequantizeLinear` node pairs around them. The runtime is free to
  fuse a QDQ region into a real INT8 kernel, or to ignore it and run FP32. This is the
  portable form and the one TensorRT, QNN, and most NPU compilers expect.
- **QOperator** - quantized operators are written directly (`QLinearConv`, `QLinearMatMul`,
  ...). More compact, but the graph only runs where those exact ops are implemented.

Both are exercised in this repo; `qdq` is the default because it is what edge toolchains
consume.

## Accuracy vs latency

Real numbers, produced by `./scripts/run_precision_pipeline.sh` on the machine described
below. Reproduce with the commands in steps 10-12. The committed artifact is
`artifacts/precision_matrix.json`, and the generated report is
`reports/accuracy_vs_latency.md`.

Run context:

- `Darwin arm64`, Apple M3 Pro, 12 logical cores, `OMP_NUM_THREADS=4`
- Python 3.12.12, onnxruntime 1.28.0, torch 2.13.0
- Providers available: `CoreMLExecutionProvider`, `AzureExecutionProvider`, `CPUExecutionProvider` (benchmarked on `CPUExecutionProvider`)
- `mode=core`, `batch_size=1`, `warmup=50`, `iters=500`
- Accuracy: synthetic validation set, 2048 samples, TinyCNN trained 25 epochs

| Precision | p50 ms | p95 ms | FPS | Size MB | Accuracy | Speedup | Size reduction | Accuracy drop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fp32 | 0.027 | 0.060 | 28648.8 | 0.524 | 66.65% | 1.00x | 1.00x | +0.00 pp |
| int8-static | 0.031 | 0.068 | 26867.3 | 0.139 | 62.89% | 0.87x | 3.76x | +3.76 pp |
| fp16 | 0.036 | 0.079 | 23156.8 | 0.263 | 66.60% | 0.74x | 1.99x | +0.05 pp |
| int8-static-mixed | 0.061 | 0.128 | 14127.2 | 0.140 | 66.55% | 0.44x | 3.74x | +0.10 pp |
| int8-dynamic | 0.100 | 0.202 | 8433.3 | 0.137 | 66.21% | 0.27x | 3.83x | +0.44 pp |

Pareto frontier on this host: **fp32 only**. A configuration is on the frontier when no
other configuration is both at least as accurate and at least as fast. Here FP32 is
simultaneously the most accurate and the fastest, so every quantized variant is dominated
on the latency axis and only wins on the size axis.

### Reading that honestly

TinyCNN is 0.5 MB. At batch 1 its FP32 kernels already run in 27 microseconds on an M3 Pro
core, and the QDQ dequantize/requantize traffic that INT8 adds costs more than the INT8
arithmetic saves. Batching does not rescue it either; the same matrix at batch 32 gives:

| Precision | p50 ms (4 threads) | p50 ms (1 thread) |
| --- | --- | --- |
| fp32 | 0.543 | 0.385 |
| fp16 | 0.556 | 0.384 |
| int8-static | 0.665 | 0.658 |
| int8-static-mixed | 0.839 | 0.776 |
| int8-dynamic | 2.581 | 2.319 |

So on this target the correct conclusion is: **quantization buys 3.8x model size, not
speed.** Quantization pays for itself on latency when the model is large enough to be
memory-bandwidth bound, or when the target has dedicated INT8 hardware (Hexagon/NPU,
Jetson DLA, TensorRT INT8) rather than a well-optimised FP32 NEON path. Publishing a
speedup number that this hardware did not produce would be the easier thing to do and the
wrong one.

### The accuracy gate is doing its job

With the default 1.0 pp budget, `pareto_report.py` exits nonzero on this matrix:

```text
Accuracy budget exceeded (max 1.00pp): int8-static (onnxruntime/cpu) drop 3.76pp
```

Fully static INT8 loses 3.76 pp here. Dynamic INT8 loses only 0.44 pp on the same weights,
which points straight at the activation scales: this model's decision signal lives in small
differences between per-channel means of a `N(0,1)` input, and a per-tensor activation
scale chosen from the observed min/max quantizes most of that signal away. Dynamic
quantization recomputes the scale from the tensor it actually receives, so it keeps more of
it.

A per-layer sensitivity sweep (2048 validation samples, QDQ, per-channel, 512 calibration
samples) locates the damage:

| Static INT8 configuration | Accuracy | Drop vs FP32 |
| --- | --- | --- |
| all layers quantized | 62.89% | 3.76 pp |
| `/conv2/Conv` left in FP32 | 62.89% | 3.76 pp |
| `/conv1/Conv` left in FP32 | 63.13% | 3.52 pp |
| `/fc1/Gemm` left in FP32 | 63.13% | 3.52 pp |
| `/fc2/Gemm` left in FP32 | 66.31% | 0.34 pp |
| `/conv1/Conv` + `/fc2/Gemm` left in FP32 | 66.55% | 0.10 pp |

The final classifier layer carries almost all of it. Changing the calibration method does
not help (`minmax` 62.89%, `entropy` 62.89%, `percentile` 63.23%), which is the expected
signature of a layer that is genuinely sensitive rather than badly calibrated. Keeping two
layers in FP32 costs 0.001 MB and brings the drop to 0.10 pp:

```bash
python src/quantize_static.py \
  --in-onnx artifacts/model.onnx \
  --out-onnx artifacts/model.int8.static.mixed.onnx \
  --checkpoint artifacts/model.pt \
  --calib-samples 512 --quant-format qdq --per-channel \
  --exclude-nodes /conv1/Conv,/fc2/Gemm
```

That variant is what `scripts/run_precision_pipeline.sh` builds by default as
`int8-static-mixed`.

## Edge / ARM benchmarking

`deploy/arm/` runs the same precision matrix on CPU-only ARM targets: Raspberry Pi 4/5,
generic ARM64 Linux (Graviton, Ampere), and Apple Silicon. It is the CPU counterpart to
`deploy/jetson/`, which covers the CUDA/TensorRT path.

```bash
./deploy/arm/benchmark_arm.sh

# pin cores and threads for a repeatable number
THREADS=4 CPU_LIST=0-3 ./deploy/arm/benchmark_arm.sh

# single-thread latency, closer to a per-core edge budget
THREADS=1 ITERS=1000 ./deploy/arm/benchmark_arm.sh
```

Before benchmarking it prints the things that silently invalidate a run - thermal zone
temperatures, Raspberry Pi `vcgencmd get_throttled` flags, and the CPU frequency governor -
then fixes the thread budget (`OMP_NUM_THREADS`, `ORT_NUM_THREADS`, `MKL_NUM_THREADS`,
`OPENBLAS_NUM_THREADS`) and optionally the CPU affinity via `taskset`.

Every matrix carries a `platform` block so a number is never read out of context:

```json
{
  "system": "Darwin",
  "machine": "arm64",
  "cpu_model": "Apple M3 Pro",
  "is_arm": true,
  "cpu_count": 12,
  "omp_num_threads": "4",
  "onnxruntime_version": "1.28.0",
  "onnxruntime_available_providers": ["CoreMLExecutionProvider", "AzureExecutionProvider", "CPUExecutionProvider"],
  "python_version": "3.12.12",
  "torch_version": "2.13.0"
}
```

`machine` is what separates `x86_64` from `aarch64`/`arm64`, and
`onnxruntime_available_providers` usually explains a cross-platform difference better than
clock speed does.

To compare x86 and ARM, run the identical benchmark config on both and diff the bench
JSONs:

```bash
python src/compare_bench_json.py \
  --reference artifacts/bench_x86.json \
  --candidate artifacts/bench_arm.json \
  --reference-label x86_ort \
  --candidate-label arm_ort \
  --out artifacts/x86_vs_arm_compare.json
```

The comparison only means something when `mode`, `batch_size`, `warmup`, `iters` and the
thread budget match on both sides. Check the `platform` block of each matrix before
quoting a speedup. Full instructions, including how to record a per-device baseline and
how to run latency-only on a board where torch will not install, are in
[`deploy/arm/README.md`](deploy/arm/README.md).

## Jetson / Orin flow

```bash
./deploy/jetson/check_env.sh
./deploy/jetson/setup_power.sh 0
BACKEND=ort BENCH_MODE=e2e ./deploy/jetson/benchmark_jetson.sh
```

TensorRT flow with `trtexec`:

```bash
ONNX_PATH=artifacts/model.onnx ENGINE_PATH=artifacts/model.plan PRECISION=fp16 ./deploy/jetson/build_trt_engine.sh
BACKEND=tensorrt ENGINE_PATH=artifacts/model.plan THRESHOLD=1.20 ./deploy/jetson/benchmark_jetson.sh
```

This produces `artifacts/bench_trt.json` in the same format expected by the regression gate.

One-command ORT vs TensorRT matrix:

```bash
./deploy/jetson/run_backend_matrix.sh
```

Outputs:

- `artifacts/bench_ort_jetson.json`
- `artifacts/bench_trt.json`
- `artifacts/backend_compare.json`

Defaults use p95 regression gates (`THRESHOLD_ORT=1.10`, `THRESHOLD_TRT=1.10`) against:

- `artifacts/baseline_jetson_ort.json`
- `artifacts/baseline_trt.json`

Compare x86 and Jetson with the same benchmark config:

```bash
JETSON_BENCH=artifacts/bench_ort_jetson.json BACKEND=ort MODE=e2e ./scripts/compare_x86_jetson.sh
```

### Jetson Runner Setup (for nightly workflow)

If `Jetson Nightly Benchmark` stays queued, your repo likely has no self-hosted runner with labels:
`self-hosted`, `linux`, `arm64`, `jetson`.

On the Jetson device:

```bash
export RUNNER_TOKEN=<token-from-github-runner-ui>
./deploy/jetson/setup_actions_runner.sh
```

Then verify:

```bash
gh api repos/JafarBanar/mini-ai-deploy-pipeline/actions/runners
```

## ROS2 node package

`ros2_node/` is a proper ROS2 Python package (`edge_inference_node`) with a launch file.

From a ROS2 workspace root:

```bash
mkdir -p src
rsync -a <path-to-this-repo>/ros2_node/ src/edge_inference_node/
colcon build --packages-select edge_inference_node
source install/setup.bash
ros2 launch edge_inference_node inference.launch.py backend:=ort model_path:=<abs-path-to-model.onnx>
```

It subscribes to `/camera/image`, runs preprocess -> inference -> postprocess, and publishes JSON metrics on `/inference_metrics`.
Key params: `backend`, `model_path`, `batch_size`, `device`, `precision`, `image_topic`, `metrics_topic`.

## CI behavior

On every push/PR, GitHub Actions runs:

1. training
2. export
3. parity check
4. smoke test
5. benchmark (+ telemetry artifact)
6. p95 regression gate
7. PyTorch-vs-ONNX accuracy comparison
8. FP32-vs-INT8 benchmark comparison
9. precision matrix (fp32 / fp16 / int8 dynamic / int8 static)
10. accuracy-vs-latency report
11. benchmark sweep

The CI gate uses `artifacts/baseline_ci.json` with a 10% p95 threshold for hosted-runner stability.

The CI accuracy report runs with `--no-gate`. The CI model trains for 2 epochs on 512
validation samples, so its accuracy is too noisy to gate on. The gate itself - nonzero exit
on a budget violation - is covered by `tests/test_pareto_report.py`, and is enabled by
default for local runs (`scripts/run_precision_pipeline.sh`) and edge runs
(`deploy/arm/benchmark_arm.sh`).

CI also has no `onnxconverter-common`, so the FP16 step there exercises the built-in
graph-rewrite fallback in `src/quantize_fp16.py` on every push.

Nightly self-hosted Jetson workflow:

```text
.github/workflows/jetson-nightly.yml
```

Nightly Jetson runs ORT and TensorRT benchmarks on-device via `deploy/jetson/run_backend_matrix.sh` with p95 gates.

## GitHub CLI token fix

If `gh auth status` says token is invalid:

```bash
gh auth login -h github.com
gh auth status
```

## Connection issue and SSH setup

If `gh` says token invalid in one terminal but valid in another, usually one of these is different:

- shell session/environment
- keychain access
- network route (VPN/proxy/firewall)

Check:

```bash
which gh
gh --version
gh auth status
```

Switch git remote to SSH:

```bash
git remote set-url origin git@github.com:JafarBanar/mini-ai-deploy-pipeline.git
git remote -v
ssh -T git@github.com
git push
```
