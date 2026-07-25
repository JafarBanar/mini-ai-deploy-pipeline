import json

import pytest

from pareto_report import (
    accuracy_budget_violations,
    ascii_scatter,
    build_rows,
    generate_report,
    pareto_frontier,
)
from precision_matrix import MATRIX_SCHEMA, collect_platform_metadata, make_cell


def _row(label: str, p50: float, accuracy: float | None) -> dict:
    return {"label": label, "p50_ms": p50, "accuracy": accuracy}


def test_pareto_frontier_drops_dominated_rows():
    fast_and_accurate = _row("int8-static", 0.5, 0.90)
    slow_and_less_accurate = _row("fp32", 1.0, 0.89)
    middling = _row("int8-dynamic", 0.8, 0.88)

    frontier = pareto_frontier([slow_and_less_accurate, middling, fast_and_accurate])
    labels = {r["label"] for r in frontier}

    assert labels == {"int8-static"}


def test_pareto_frontier_keeps_genuine_tradeoffs():
    rows = [
        _row("fp32", 1.00, 0.910),
        _row("fp16", 0.70, 0.909),
        _row("int8-static", 0.40, 0.902),
        _row("int8-dynamic", 0.90, 0.860),
    ]
    labels = {r["label"] for r in pareto_frontier(rows)}

    # fp32 is most accurate, int8-static is fastest, fp16 sits between them.
    # int8-dynamic is slower AND less accurate than fp16, so it is dominated.
    assert labels == {"fp32", "fp16", "int8-static"}


def test_pareto_frontier_keeps_exact_ties():
    rows = [_row("a", 1.0, 0.9), _row("b", 1.0, 0.9)]
    assert len(pareto_frontier(rows)) == 2


def test_pareto_frontier_skips_rows_missing_metrics():
    rows = [_row("fp32", 1.0, 0.9), _row("fp16", 0.5, None)]
    assert [r["label"] for r in pareto_frontier(rows)] == ["fp32"]


def test_ascii_scatter_renders_without_matplotlib():
    text = ascii_scatter([_row("fp32", 1.0, 0.90), _row("int8-static", 0.4, 0.89)])
    assert "p50 latency" in text
    assert "fp32" in text
    assert "int8-static" in text


def test_ascii_scatter_handles_single_point():
    text = ascii_scatter([_row("fp32", 1.0, 0.90)])
    assert "fp32" in text


def _cell(precision: str, p50: float, accuracy: float, size_mb: float) -> dict:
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
            "latency_ms": {
                "p50": p50,
                "p90": p50 * 1.1,
                "p95": p50 * 1.2,
                "p99": p50 * 1.3,
                "mean": p50 * 1.05,
                "min": p50 * 0.9,
                "max": p50 * 1.4,
            },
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


def _write_matrix(tmp_path, cells, name="precision_matrix.json"):
    matrix = {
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
    path = tmp_path / name
    path.write_text(json.dumps(matrix), encoding="utf-8")
    return path


def test_build_rows_computes_ratios_against_baseline(tmp_path):
    path = _write_matrix(
        tmp_path,
        [_cell("fp32", 1.0, 0.900, 0.40), _cell("int8-static", 0.5, 0.895, 0.10)],
    )
    matrix = json.loads(path.read_text(encoding="utf-8"))
    rows = {r["precision"]: r for r in build_rows(matrix)}

    assert rows["fp32"]["is_baseline"] is True
    assert rows["int8-static"]["speedup_x"] == pytest.approx(2.0)
    assert rows["int8-static"]["size_reduction_x"] == pytest.approx(4.0)
    assert rows["int8-static"]["accuracy_drop_pp"] == pytest.approx(0.5)


def test_accuracy_budget_violations_ignores_baseline():
    rows = [
        {"label": "fp32", "accuracy_drop_pp": 0.0, "is_baseline": True},
        {"label": "int8", "accuracy_drop_pp": 0.4, "is_baseline": False},
    ]
    assert accuracy_budget_violations(rows, max_accuracy_drop_pp=1.0) == []


def test_accuracy_budget_violations_flags_excess_drop():
    rows = [
        {"label": "fp32", "accuracy_drop_pp": 0.0, "is_baseline": True},
        {"label": "int8", "accuracy_drop_pp": 3.5, "is_baseline": False},
    ]
    violations = accuracy_budget_violations(rows, max_accuracy_drop_pp=1.0)

    assert len(violations) == 1
    assert violations[0]["label"] == "int8"


def test_generate_report_passes_within_budget(tmp_path):
    path = _write_matrix(
        tmp_path,
        [_cell("fp32", 1.0, 0.900, 0.40), _cell("int8-static", 0.5, 0.895, 0.10)],
    )
    result = generate_report(
        matrix_path=str(path),
        out_md=str(tmp_path / "report.md"),
        png_path="",
        max_accuracy_drop=1.0,
        gate=True,
    )

    assert result["violations"] == []
    assert (tmp_path / "report.md").exists()
    assert "int8-static (onnxruntime/cpu)" in result["pareto_frontier"]


def test_generate_report_exits_nonzero_when_budget_violated(tmp_path):
    path = _write_matrix(
        tmp_path,
        [_cell("fp32", 1.0, 0.900, 0.40), _cell("int8-dynamic", 0.5, 0.850, 0.10)],
    )
    out_md = tmp_path / "report.md"

    with pytest.raises(SystemExit) as excinfo:
        generate_report(
            matrix_path=str(path),
            out_md=str(out_md),
            png_path="",
            max_accuracy_drop=1.0,
            gate=True,
        )

    assert "Accuracy budget exceeded" in str(excinfo.value)
    # The report is still written so CI can publish it alongside the failure.
    assert out_md.exists()


def test_generate_report_no_gate_does_not_raise(tmp_path):
    path = _write_matrix(
        tmp_path,
        [_cell("fp32", 1.0, 0.900, 0.40), _cell("int8-dynamic", 0.5, 0.850, 0.10)],
    )
    result = generate_report(
        matrix_path=str(path),
        out_md=str(tmp_path / "report.md"),
        png_path="",
        max_accuracy_drop=1.0,
        gate=False,
    )

    assert len(result["violations"]) == 1
