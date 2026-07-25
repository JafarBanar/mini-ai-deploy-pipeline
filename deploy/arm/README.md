# ARM / edge benchmarking

`benchmark_arm.sh` runs the full precision matrix (`fp32`, `fp16`, `int8-dynamic`,
`int8-static`) on an ARM host with a fixed thread budget, then builds the
accuracy-vs-latency report. It is the ARM counterpart of `deploy/jetson/`: Jetson covers
the CUDA/TensorRT path, this covers CPU-only ARM64 targets.

Targets it is written for:

- Raspberry Pi 4 / 5 (64-bit Raspberry Pi OS or Ubuntu)
- Generic ARM64 Linux (Ampere, AWS Graviton, Orange Pi, Rock Pi)
- Apple Silicon macOS (M1/M2/M3/M4) - useful as a fast ARM proxy while developing

## What it records

The matrix artifact carries a `platform` block so a number is never read out of context:

| Field | Why it matters |
| --- | --- |
| `system`, `release`, `machine` | `uname` output; `machine` is what separates `x86_64` from `aarch64`/`arm64` |
| `is_arm` | boolean convenience flag derived from `machine` |
| `cpu_model` | `sysctl machdep.cpu.brand_string` on macOS, `/proc/cpuinfo` on Linux |
| `cpu_count` | logical cores visible to the process |
| `omp_num_threads`, `ort_num_threads` | the thread budget actually in force during the run |
| `onnxruntime_version`, `onnxruntime_available_providers` | build differences change kernel selection more than clock speed does |
| `python_version`, `torch_version` | reproducibility |

The script additionally prints, before benchmarking, the facts that are not worth
storing but do invalidate a run if they are wrong:

- thermal zone temperatures (`/sys/class/thermal/thermal_zone*/temp`)
- Raspberry Pi throttling flags (`vcgencmd get_throttled`, `vcgencmd measure_temp`)
- the CPU frequency governor

A non-zero `get_throttled` value or an `ondemand`/`powersave` governor means the
latency numbers describe a throttled machine, not the model.

## Setup

```bash
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev build-essential
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Raspberry Pi, `pip install torch` can be slow or unavailable for your Python
version. Training and accuracy scoring need torch; pure latency benchmarking does not.
If torch will not install, produce the ONNX models on an x86 host, copy
`artifacts/*.onnx` to the device, and run with `--no-accuracy`:

```bash
python src/precision_matrix.py --no-accuracy --out artifacts/precision_matrix_arm.json
```

## Run it

```bash
./deploy/arm/benchmark_arm.sh
```

Useful overrides:

```bash
# pin to 4 cores and 4 threads for a repeatable number
THREADS=4 CPU_LIST=0-3 ./deploy/arm/benchmark_arm.sh

# single-thread latency, which is what a per-core edge budget usually looks like
THREADS=1 ITERS=1000 ./deploy/arm/benchmark_arm.sh

# include preprocessing and postprocessing in the timing
MODE=e2e WARMUP=50 ITERS=500 ./deploy/arm/benchmark_arm.sh

# latency only, no accuracy gate (models copied in from another host)
GATE=0 ./deploy/arm/benchmark_arm.sh
```

Outputs:

- `artifacts/precision_matrix_arm.json`
- `reports/precision_matrix_arm.md`
- `reports/accuracy_vs_latency_arm.md`

## Recording a baseline

Latency baselines are per-device. Do not reuse an x86 baseline on ARM.

1. Put the machine in a steady state: `performance` governor, no throttling, no other load.
2. Run once to warm the page cache, then run again for the recorded numbers.
3. Copy the ORT bench JSON you want to gate on into `artifacts/`, following the existing
   naming convention (`baseline_*.json` files are committed, `bench*.json` are not):

```bash
python src/benchmark.py \
  --backend ort --model artifacts/model.onnx \
  --mode core --warmup 50 --iters 500 \
  --out artifacts/bench_arm.json

cp artifacts/bench_arm.json artifacts/baseline_arm.json
```

4. Gate later runs against it:

```bash
python src/gate_regression.py \
  --current artifacts/bench_arm.json \
  --baseline artifacts/baseline_arm.json \
  --threshold 1.10
```

Use a looser threshold on passively cooled boards (`1.15`-`1.20`); a Pi under load drifts
more than a desktop does.

## Comparing x86 and ARM

Run the same benchmark config on both hosts, then diff the bench JSONs:

```bash
# on x86
python src/benchmark.py --backend ort --model artifacts/model.onnx \
  --mode core --warmup 50 --iters 500 --out artifacts/bench_x86.json

# after copying artifacts/bench_arm.json over
python src/compare_bench_json.py \
  --reference artifacts/bench_x86.json \
  --candidate artifacts/bench_arm.json \
  --reference-label x86_ort \
  --candidate-label arm_ort \
  --out artifacts/x86_vs_arm_compare.json
```

The comparison is only meaningful when `mode`, `batch_size`, `warmup`, `iters` and the
thread budget match on both sides. Check the `platform` block of each precision matrix
before quoting a speedup.
