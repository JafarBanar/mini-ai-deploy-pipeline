# Precision matrix

- Generated: `2026-07-25T15:38:25Z`
- Platform: `Darwin arm64` (Apple M3 Pro, 12 logical cores)
- Python `3.12.12`, onnxruntime `1.28.0`, torch `2.13.0`
- ORT providers available: `CoreMLExecutionProvider, AzureExecutionProvider, CPUExecutionProvider`
- OMP_NUM_THREADS: `4`
- Benchmark: mode=`core`, batch_size=1, warmup=50, iters=500
- Accuracy: `synthetic` validation set, 2048 samples

| Precision | Backend | Device | Providers | p50 ms | p90 ms | p95 ms | p99 ms | FPS | Size MB | Accuracy | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fp32 | onnxruntime | cpu | CPUExecutionProvider | 0.027 | 0.050 | 0.060 | 0.096 | 28648.8 | 0.524 | 66.65% | ok |
| fp16 | onnxruntime | cpu | CPUExecutionProvider | 0.036 | 0.068 | 0.079 | 0.125 | 23156.8 | 0.263 | 66.60% | ok |
| int8-dynamic | onnxruntime | cpu | CPUExecutionProvider | 0.100 | 0.171 | 0.202 | 0.347 | 8433.3 | 0.137 | 66.21% | ok |
| int8-static | onnxruntime | cpu | CPUExecutionProvider | 0.031 | 0.057 | 0.068 | 0.095 | 26867.3 | 0.139 | 62.89% | ok |
| int8-static-mixed | onnxruntime | cpu | CPUExecutionProvider | 0.061 | 0.112 | 0.128 | 0.165 | 14127.2 | 0.140 | 66.55% | ok |
