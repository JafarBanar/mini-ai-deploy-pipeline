import json

import pytest

from precision_matrix import (
    CELL_KEYS,
    MATRIX_KEYS,
    MATRIX_SCHEMA,
    collect_platform_metadata,
    make_cell,
    validate_matrix,
)


def _latency(p50: float) -> dict:
    return {
        "p50": p50,
        "p90": p50 * 1.1,
        "p95": p50 * 1.2,
        "p99": p50 * 1.3,
        "mean": p50 * 1.05,
        "min": p50 * 0.9,
        "max": p50 * 1.4,
    }


def _matrix(cells: list[dict]) -> dict:
    return {
        "schema": MATRIX_SCHEMA,
        "created_utc": "2026-01-01T00:00:00Z",
        "checkpoint": "artifacts/model.pt",
        "dataset": "synthetic",
        "data_dir": "artifacts/data",
        "val_samples": 256,
        "seed": 43,
        "mode": "core",
        "batch_size": 1,
        "warmup": 5,
        "iters": 10,
        "baseline_precision": "fp32",
        "platform": collect_platform_metadata(),
        "cells": cells,
    }


def _available_cell(precision: str, p50: float, accuracy: float, size_mb: float) -> dict:
    cell = make_cell(
        precision=precision,
        backend_requested="ort",
        device="cpu",
        model_path=f"artifacts/{precision}.onnx",
        mode="core",
        batch_size=1,
        warmup=5,
        iters=10,
    )
    cell.update(
        {
            "backend": "onnxruntime",
            "backend_extra": {"providers": ["CPUExecutionProvider"], "device": "cpu"},
            "available": True,
            "latency_ms": _latency(p50),
            "fps": 1000.0 / p50,
            "model_size_bytes": int(size_mb * 1024 * 1024),
            "model_size_mb": size_mb,
            "peak_rss_mb": 100.0,
            "accuracy": {
                "dataset": "synthetic",
                "data_dir": "artifacts/data",
                "total_samples": 256,
                "pytorch_acc": accuracy,
                "onnx_acc": accuracy,
                "pred_match_rate": 1.0,
            },
        }
    )
    return cell


def test_make_cell_has_full_schema():
    cell = make_cell("fp32", "ort", "cpu", "artifacts/model.onnx", "core", 1, 5, 10)
    assert set(CELL_KEYS).issubset(cell.keys())
    assert cell["available"] is False
    assert cell["latency_ms"] is None


def test_platform_metadata_is_offline_and_populated():
    meta = collect_platform_metadata()
    for key in ("system", "machine", "python_version", "is_arm", "cpu_count"):
        assert key in meta
    assert isinstance(meta["is_arm"], bool)
    assert isinstance(meta["onnxruntime_available_providers"], list)


def test_matrix_json_round_trips(tmp_path):
    matrix = _matrix(
        [
            _available_cell("fp32", 1.0, 0.90, 0.20),
            _available_cell("int8-static", 0.6, 0.895, 0.06),
        ]
    )
    assert validate_matrix(matrix) is True

    path = tmp_path / "precision_matrix.json"
    path.write_text(json.dumps(matrix, indent=2), encoding="utf-8")
    reloaded = json.loads(path.read_text(encoding="utf-8"))

    assert validate_matrix(reloaded) is True
    assert reloaded == matrix
    assert set(MATRIX_KEYS).issubset(reloaded.keys())


def test_unavailable_cell_is_valid_without_latency():
    cell = make_cell("fp16", "ort", "cpu", "artifacts/model.fp16.onnx", "core", 1, 5, 10)
    cell["error"] = "model file not found: artifacts/model.fp16.onnx"
    assert validate_matrix(_matrix([cell])) is True


def test_validate_rejects_missing_keys():
    matrix = _matrix([_available_cell("fp32", 1.0, 0.9, 0.2)])
    del matrix["platform"]
    with pytest.raises(ValueError):
        validate_matrix(matrix)


def test_validate_rejects_bad_schema_version():
    matrix = _matrix([])
    matrix["schema"] = "precision_matrix/v999"
    with pytest.raises(ValueError):
        validate_matrix(matrix)


def test_validate_rejects_available_cell_without_percentiles():
    cell = _available_cell("fp32", 1.0, 0.9, 0.2)
    del cell["latency_ms"]["p99"]
    with pytest.raises(ValueError):
        validate_matrix(_matrix([cell]))
