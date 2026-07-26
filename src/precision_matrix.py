from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from typing import Any

try:
    from .benchmark import benchmark_backend  # type: ignore[attr-defined]
except ImportError:
    from benchmark import benchmark_backend


def _load_compare_accuracy():
    """Import compare_accuracy on demand.

    accuracy_compare pulls in torch and onnxruntime. Importing it at module
    level would make every consumer of this module — including the schema
    validator used by pareto_report — require the full training stack just to
    read a JSON artifact.
    """
    try:
        from .accuracy_compare import compare_accuracy  # type: ignore[attr-defined]
    except ImportError:
        from accuracy_compare import compare_accuracy
    return compare_accuracy


MATRIX_SCHEMA = "precision_matrix/v1"

MATRIX_KEYS = (
    "schema",
    "created_utc",
    "checkpoint",
    "dataset",
    "data_dir",
    "val_samples",
    "seed",
    "mode",
    "batch_size",
    "warmup",
    "iters",
    "baseline_precision",
    "platform",
    "cells",
)

CELL_KEYS = (
    "precision",
    "backend",
    "backend_requested",
    "backend_extra",
    "model_path",
    "device",
    "mode",
    "batch_size",
    "warmup",
    "iters",
    "available",
    "error",
    "latency_ms",
    "fps",
    "dropped_frames",
    "queue_depth",
    "model_size_bytes",
    "model_size_mb",
    "peak_rss_mb",
    "accuracy",
)

LATENCY_KEYS = ("p50", "p90", "p95", "p99", "mean", "min", "max")

DEFAULT_PRECISIONS = ("fp32", "fp16", "int8-dynamic", "int8-static")

DEFAULT_MODEL_PATHS = {
    "fp32": "artifacts/model.onnx",
    "fp16": "artifacts/model.fp16.onnx",
    "int8-dynamic": "artifacts/model.int8.onnx",
    "int8-static": "artifacts/model.int8.static.onnx",
    # Optional 5th cell: static INT8 with quantization-sensitive layers left in FP32.
    # Not in DEFAULT_PRECISIONS; opt in with --precisions.
    "int8-static-mixed": "artifacts/model.int8.static.mixed.onnx",
}


def _parse_str_list(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def _cpu_model() -> str | None:
    try:
        if sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return out.stdout.strip() or None
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.split(":")[0].strip() in {"model name", "Model", "Hardware"}:
                        return line.split(":", 1)[1].strip()
    except Exception:  # pragma: no cover - best effort only
        return None
    return None


def _peak_rss_mb() -> float | None:
    try:
        import resource
    except ImportError:  # pragma: no cover - non-POSIX
        return None
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports kilobytes.
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return float(raw) / divisor


def collect_platform_metadata() -> dict[str, Any]:
    """Platform facts that make an x86-vs-ARM comparison interpretable.

    Hostname is deliberately excluded so the artifact can be committed.
    """
    uname = platform.uname()
    meta: dict[str, Any] = {
        "system": uname.system,
        "release": uname.release,
        "machine": uname.machine,
        "processor": uname.processor or None,
        "cpu_model": _cpu_model(),
        "is_arm": uname.machine.lower() in {"arm64", "aarch64", "armv7l", "armv8l"},
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "ort_num_threads": os.environ.get("ORT_NUM_THREADS"),
        "onnxruntime_version": None,
        "onnxruntime_available_providers": [],
        "torch_version": None,
    }
    try:
        import onnxruntime as ort

        meta["onnxruntime_version"] = ort.__version__
        meta["onnxruntime_available_providers"] = list(ort.get_available_providers())
    except Exception:  # pragma: no cover - ORT is a hard dep in practice
        pass
    try:
        import torch

        meta["torch_version"] = torch.__version__
    except Exception:  # pragma: no cover
        pass
    return meta


def make_cell(
    precision: str,
    backend_requested: str,
    device: str,
    model_path: str,
    mode: str,
    batch_size: int,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    """Empty cell with every schema key present, so JSON rows stay uniform."""
    return {
        "precision": precision,
        "backend": None,
        "backend_requested": backend_requested,
        "backend_extra": {},
        "model_path": model_path,
        "device": device,
        "mode": mode,
        "batch_size": batch_size,
        "warmup": warmup,
        "iters": iters,
        "available": False,
        "error": None,
        "latency_ms": None,
        "fps": None,
        "dropped_frames": 0,
        "queue_depth": 0,
        "model_size_bytes": None,
        "model_size_mb": None,
        "peak_rss_mb": None,
        "accuracy": None,
    }


def validate_matrix(matrix: dict[str, Any]) -> bool:
    """Raise ValueError if the artifact does not match the documented schema."""
    missing = [k for k in MATRIX_KEYS if k not in matrix]
    if missing:
        raise ValueError(f"precision_matrix is missing top-level keys: {missing}")
    if matrix["schema"] != MATRIX_SCHEMA:
        raise ValueError(f"Unsupported schema: {matrix['schema']!r} (expected {MATRIX_SCHEMA!r})")
    if not isinstance(matrix["cells"], list):
        raise ValueError("precision_matrix['cells'] must be a list")
    for i, cell in enumerate(matrix["cells"]):
        cell_missing = [k for k in CELL_KEYS if k not in cell]
        if cell_missing:
            raise ValueError(f"cell {i} is missing keys: {cell_missing}")
        if cell["available"]:
            latency = cell["latency_ms"] or {}
            latency_missing = [k for k in LATENCY_KEYS if k not in latency]
            if latency_missing:
                raise ValueError(f"cell {i} latency_ms is missing keys: {latency_missing}")
    return True


def _render_markdown(matrix: dict[str, Any]) -> str:
    meta = matrix["platform"]
    lines = [
        "# Precision matrix",
        "",
        f"- Generated: `{matrix['created_utc']}`",
        f"- Platform: `{meta['system']} {meta['machine']}` "
        f"({meta.get('cpu_model') or 'unknown CPU'}, {meta.get('cpu_count')} logical cores)",
        f"- Python `{meta['python_version']}`, onnxruntime `{meta['onnxruntime_version']}`, "
        f"torch `{meta['torch_version']}`",
        f"- ORT providers available: `{', '.join(meta['onnxruntime_available_providers']) or 'none'}`",
        f"- OMP_NUM_THREADS: `{meta.get('omp_num_threads') or 'unset'}`",
        f"- Benchmark: mode=`{matrix['mode']}`, batch_size={matrix['batch_size']}, "
        f"warmup={matrix['warmup']}, iters={matrix['iters']}",
        f"- Accuracy: `{matrix['dataset']}` validation set, {matrix['val_samples']} samples",
        "",
        "| Precision | Backend | Device | Providers | p50 ms | p90 ms | p95 ms | p99 ms | FPS | Size MB | Accuracy | Status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for cell in matrix["cells"]:
        providers = ", ".join(cell.get("backend_extra", {}).get("providers", [])) or "-"
        if cell["available"]:
            latency = cell["latency_ms"]
            acc = cell["accuracy"]["onnx_acc"] if cell["accuracy"] else None
            lines.append(
                "| {precision} | {backend} | {device} | {providers} | {p50:.3f} | {p90:.3f} | "
                "{p95:.3f} | {p99:.3f} | {fps:.1f} | {size:.3f} | {acc} | ok |".format(
                    precision=cell["precision"],
                    backend=cell["backend"],
                    device=cell["device"],
                    providers=providers,
                    p50=latency["p50"],
                    p90=latency["p90"],
                    p95=latency["p95"],
                    p99=latency["p99"],
                    fps=cell["fps"],
                    size=cell["model_size_mb"],
                    acc=f"{acc * 100:.2f}%" if acc is not None else "n/a",
                )
            )
        else:
            lines.append(
                f"| {cell['precision']} | {cell['backend_requested']} | {cell['device']} | - | - | - | - | - | - | - | - | "
                f"unavailable: {cell['error']} |"
            )
    lines.append("")
    return "\n".join(lines)


def run_matrix(
    checkpoint_path: str = "artifacts/model.pt",
    model_paths: dict[str, str] | None = None,
    precisions: list[str] | None = None,
    backends: list[str] | None = None,
    devices: list[str] | None = None,
    mode: str = "core",
    batch_size: int = 1,
    warmup: int = 20,
    iters: int = 200,
    dataset: str | None = None,
    data_dir: str | None = None,
    val_samples: int | None = 1024,
    acc_batch_size: int = 128,
    seed: int = 43,
    download: bool = True,
    measure_accuracy: bool = True,
    baseline_precision: str = "fp32",
    out_json: str = "artifacts/precision_matrix.json",
    out_md: str = "reports/precision_matrix.md",
) -> dict[str, Any]:
    model_paths = {**DEFAULT_MODEL_PATHS, **(model_paths or {})}
    precisions = list(precisions or DEFAULT_PRECISIONS)
    backends = list(backends or ["ort"])
    devices = list(devices or ["cpu"])

    accuracy_cache: dict[str, dict[str, Any] | None] = {}
    resolved_dataset = dataset
    resolved_data_dir = data_dir
    cells: list[dict[str, Any]] = []

    for precision in precisions:
        model_path = model_paths.get(precision)
        for backend in backends:
            for device in devices:
                cell = make_cell(
                    precision=precision,
                    backend_requested=backend,
                    device=device,
                    model_path=model_path or "",
                    mode=mode,
                    batch_size=batch_size,
                    warmup=warmup,
                    iters=iters,
                )
                if not model_path:
                    cell["error"] = f"no model path configured for precision {precision!r}"
                    cells.append(cell)
                    continue
                if not os.path.exists(model_path):
                    cell["error"] = f"model file not found: {model_path}"
                    cells.append(cell)
                    continue

                print(f"== {precision} | backend={backend} device={device} | {model_path}")
                try:
                    stats = benchmark_backend(
                        backend=backend,
                        model_path=model_path,
                        batch_size=batch_size,
                        warmup=warmup,
                        iters=iters,
                        mode=mode,
                        device=device,
                        precision="fp32",
                        out_json=None,
                    )
                except Exception as exc:
                    cell["error"] = f"{type(exc).__name__}: {exc}"
                    cells.append(cell)
                    continue

                size_bytes = os.path.getsize(model_path)
                cell.update(
                    {
                        "backend": stats["backend"],
                        "backend_extra": stats["backend_extra"],
                        "available": True,
                        "latency_ms": stats["latency_ms"],
                        "fps": stats["fps"],
                        "dropped_frames": stats["dropped_frames"],
                        "queue_depth": stats["queue_depth"],
                        "model_size_bytes": size_bytes,
                        "model_size_mb": size_bytes / (1024.0 * 1024.0),
                        "peak_rss_mb": _peak_rss_mb(),
                    }
                )
                if mode == "e2e" and "stage_latency_ms" in stats:
                    cell["stage_latency_ms"] = stats["stage_latency_ms"]

                if measure_accuracy:
                    if model_path not in accuracy_cache:
                        try:
                            compare_accuracy = _load_compare_accuracy()
                            accuracy_cache[model_path] = compare_accuracy(
                                checkpoint_path=checkpoint_path,
                                onnx_path=model_path,
                                dataset=dataset,
                                data_dir=data_dir,
                                val_samples=val_samples,
                                batch_size=acc_batch_size,
                                seed=seed,
                                download=download,
                            )
                        except Exception as exc:
                            print(f"accuracy unavailable for {model_path}: {exc}")
                            accuracy_cache[model_path] = None
                    accuracy = accuracy_cache[model_path]
                    cell["accuracy"] = accuracy
                    if accuracy:
                        resolved_dataset = resolved_dataset or accuracy["dataset"]
                        resolved_data_dir = resolved_data_dir or accuracy["data_dir"]

                cells.append(cell)

    matrix: dict[str, Any] = {
        "schema": MATRIX_SCHEMA,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": checkpoint_path,
        "dataset": resolved_dataset or "unknown",
        "data_dir": resolved_data_dir or "unknown",
        "val_samples": val_samples,
        "seed": seed,
        "mode": mode,
        "batch_size": batch_size,
        "warmup": warmup,
        "iters": iters,
        "baseline_precision": baseline_precision,
        "platform": collect_platform_metadata(),
        "cells": cells,
    }
    validate_matrix(matrix)

    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(matrix, f, indent=2)
    print(f"Wrote precision matrix: {out_json}")

    if out_md:
        os.makedirs(os.path.dirname(out_md) or ".", exist_ok=True)
        with open(out_md, "w", encoding="utf-8") as f:
            f.write(_render_markdown(matrix))
        print(f"Wrote markdown table: {out_md}")

    return matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark and score every precision on every available backend/provider."
    )
    parser.add_argument("--checkpoint", default="artifacts/model.pt")
    parser.add_argument("--fp32-onnx", default=DEFAULT_MODEL_PATHS["fp32"])
    parser.add_argument("--fp16-onnx", default=DEFAULT_MODEL_PATHS["fp16"])
    parser.add_argument("--int8-dynamic-onnx", default=DEFAULT_MODEL_PATHS["int8-dynamic"])
    parser.add_argument("--int8-static-onnx", default=DEFAULT_MODEL_PATHS["int8-static"])
    parser.add_argument(
        "--int8-static-mixed-onnx", default=DEFAULT_MODEL_PATHS["int8-static-mixed"]
    )
    parser.add_argument("--precisions", default=",".join(DEFAULT_PRECISIONS))
    parser.add_argument("--backends", default="ort")
    parser.add_argument("--devices", default="cpu")
    parser.add_argument("--mode", choices=["core", "e2e"], default="core")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--dataset", choices=["synthetic", "cifar10"], default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--val-samples", type=int, default=1024)
    parser.add_argument("--acc-batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--accuracy", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--baseline-precision", default="fp32")
    parser.add_argument("--out", default="artifacts/precision_matrix.json")
    parser.add_argument("--out-md", default="reports/precision_matrix.md")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_matrix(
        checkpoint_path=args.checkpoint,
        model_paths={
            "fp32": args.fp32_onnx,
            "fp16": args.fp16_onnx,
            "int8-dynamic": args.int8_dynamic_onnx,
            "int8-static": args.int8_static_onnx,
            "int8-static-mixed": args.int8_static_mixed_onnx,
        },
        precisions=_parse_str_list(args.precisions),
        backends=_parse_str_list(args.backends),
        devices=_parse_str_list(args.devices),
        mode=args.mode,
        batch_size=args.batch_size,
        warmup=args.warmup,
        iters=args.iters,
        dataset=args.dataset,
        data_dir=args.data_dir,
        val_samples=args.val_samples,
        acc_batch_size=args.acc_batch_size,
        seed=args.seed,
        download=args.download,
        measure_accuracy=args.accuracy,
        baseline_precision=args.baseline_precision,
        out_json=args.out,
        out_md=args.out_md,
    )
