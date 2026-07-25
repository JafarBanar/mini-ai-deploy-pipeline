# Accuracy vs latency

Generated from `precision_matrix/v1` at `2026-07-25T15:38:25Z`.

## Run context

- Platform: `Darwin arm64` (Apple M3 Pro, 12 logical cores)
- Architecture class: ARM
- Python `3.12.12`, onnxruntime `1.28.0`, torch `2.13.0`
- ORT providers available: `CoreMLExecutionProvider, AzureExecutionProvider, CPUExecutionProvider`
- OMP_NUM_THREADS: `4`
- Benchmark: mode=`core`, batch_size=1, warmup=50, iters=500
- Accuracy: `synthetic` validation set, 2048 samples
- Baseline precision: `fp32`

## Results

| Precision | Backend/Device | p50 ms | p95 ms | FPS | Size MB | Accuracy | Speedup vs baseline | Size reduction | Accuracy drop (pp) | Pareto |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fp32 | onnxruntime/cpu | 0.027 | 0.060 | 28648.8 | 0.524 | 66.65% | 1.00x | 1.00x | +0.00 | yes |
| int8-static | onnxruntime/cpu | 0.031 | 0.068 | 26867.3 | 0.139 | 62.89% | 0.87x | 3.76x | +3.76 | no |
| fp16 | onnxruntime/cpu | 0.036 | 0.079 | 23156.8 | 0.263 | 66.60% | 0.74x | 1.99x | +0.05 | no |
| int8-static-mixed | onnxruntime/cpu | 0.061 | 0.128 | 14127.2 | 0.140 | 66.55% | 0.44x | 3.74x | +0.10 | no |
| int8-dynamic | onnxruntime/cpu | 0.100 | 0.202 | 8433.3 | 0.137 | 66.21% | 0.27x | 3.83x | +0.44 | no |

## Pareto frontier

A configuration is on the frontier when no other configuration is both at least as accurate and at least as fast. Everything off the frontier is strictly worse on both axes and should not be shipped.

- **fp32 (onnxruntime/cpu)** - p50 0.027 ms, accuracy 66.65%, size 0.524 MB

## Scatter

```text
accuracy
  66.65% |A      B                E                           
  66.31% |                                                   C
  65.97% |                                                    
  65.62% |                                                    
  65.28% |                                                    
  64.94% |                                                    
  64.60% |                                                    
  64.26% |                                                    
  63.92% |                                                    
  63.57% |                                                    
  63.23% |                                                    
  62.89% |   D                                                
        +----------------------------------------------------
         0.027                     0.063               0.100
         p50 latency (ms, lower is better)

  A = fp32 (onnxruntime/cpu)
  B = fp16 (onnxruntime/cpu)
  C = int8-dynamic (onnxruntime/cpu)
  D = int8-static (onnxruntime/cpu)
  E = int8-static-mixed (onnxruntime/cpu)
```

## Accuracy budget

Budget: at most **1.00 percentage points** of accuracy loss against `fp32`.

Status: **FAIL**

- int8-static (onnxruntime/cpu): drop 3.76 pp > 1.00 pp
