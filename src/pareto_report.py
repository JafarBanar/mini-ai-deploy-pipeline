from __future__ import annotations

import argparse
import json
import os
from typing import Any

try:
    from .precision_matrix import validate_matrix  # type: ignore[attr-defined]
except ImportError:
    from precision_matrix import validate_matrix


MARKERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _cell_label(cell: dict[str, Any]) -> str:
    return f"{cell['precision']} ({cell.get('backend') or cell['backend_requested']}/{cell['device']})"


def build_rows(matrix: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten available matrix cells into comparable rows.

    Each row is scored against the baseline precision measured on the same
    backend/device, so speedups never mix hardware paths.
    """
    baseline_precision = matrix.get("baseline_precision", "fp32")
    available = [c for c in matrix["cells"] if c["available"]]

    baselines: dict[tuple[str, str], dict[str, Any]] = {}
    for cell in available:
        if cell["precision"] == baseline_precision:
            baselines.setdefault((str(cell.get("backend")), cell["device"]), cell)

    rows: list[dict[str, Any]] = []
    for cell in available:
        key = (str(cell.get("backend")), cell["device"])
        baseline = baselines.get(key)
        accuracy = cell["accuracy"]["onnx_acc"] if cell.get("accuracy") else None
        base_accuracy = (
            baseline["accuracy"]["onnx_acc"] if baseline and baseline.get("accuracy") else None
        )
        row: dict[str, Any] = {
            "label": _cell_label(cell),
            "precision": cell["precision"],
            "backend": cell.get("backend") or cell["backend_requested"],
            "device": cell["device"],
            "model_path": cell["model_path"],
            "p50_ms": cell["latency_ms"]["p50"],
            "p90_ms": cell["latency_ms"]["p90"],
            "p95_ms": cell["latency_ms"]["p95"],
            "p99_ms": cell["latency_ms"]["p99"],
            "fps": cell["fps"],
            "size_mb": cell["model_size_mb"],
            "peak_rss_mb": cell["peak_rss_mb"],
            "accuracy": accuracy,
            "is_baseline": baseline is not None and cell is baseline,
            "speedup_x": None,
            "size_reduction_x": None,
            "accuracy_drop_pp": None,
        }
        if baseline is not None:
            base_p50 = baseline["latency_ms"]["p50"]
            base_size = baseline["model_size_mb"]
            if cell["latency_ms"]["p50"] > 0:
                row["speedup_x"] = base_p50 / cell["latency_ms"]["p50"]
            if cell["model_size_mb"]:
                row["size_reduction_x"] = base_size / cell["model_size_mb"]
            if accuracy is not None and base_accuracy is not None:
                row["accuracy_drop_pp"] = (base_accuracy - accuracy) * 100.0
        rows.append(row)
    return rows


def pareto_frontier(
    rows: list[dict[str, Any]],
    latency_key: str = "p50_ms",
    accuracy_key: str = "accuracy",
) -> list[dict[str, Any]]:
    """Rows not dominated on both axes (lower latency is better, higher accuracy is better).

    A row is dominated when another row is at least as good on both axes and strictly
    better on at least one. Rows missing either metric cannot be compared and are skipped.
    """
    scored = [r for r in rows if r.get(latency_key) is not None and r.get(accuracy_key) is not None]
    frontier: list[dict[str, Any]] = []
    for row in scored:
        dominated = False
        for other in scored:
            if other is row:
                continue
            no_worse = (
                other[latency_key] <= row[latency_key] and other[accuracy_key] >= row[accuracy_key]
            )
            strictly_better = (
                other[latency_key] < row[latency_key] or other[accuracy_key] > row[accuracy_key]
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(row)
    return frontier


def accuracy_budget_violations(
    rows: list[dict[str, Any]],
    max_accuracy_drop_pp: float,
) -> list[dict[str, Any]]:
    """Rows whose accuracy drop against the baseline exceeds the budget."""
    violations = []
    for row in rows:
        drop = row.get("accuracy_drop_pp")
        if drop is None or row.get("is_baseline"):
            continue
        if drop > max_accuracy_drop_pp:
            violations.append(
                {
                    "label": row["label"],
                    "accuracy_drop_pp": drop,
                    "max_accuracy_drop_pp": max_accuracy_drop_pp,
                }
            )
    return violations


def ascii_scatter(
    rows: list[dict[str, Any]],
    width: int = 52,
    height: int = 12,
) -> str:
    """Dependency-free accuracy-vs-latency scatter, so the report renders anywhere."""
    scored = [r for r in rows if r.get("p50_ms") is not None and r.get("accuracy") is not None]
    if not scored:
        return "(no rows with both latency and accuracy)"

    xs = [r["p50_ms"] for r in scored]
    ys = [r["accuracy"] for r in scored]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_span = (x_max - x_min) or 1.0
    y_span = (y_max - y_min) or 1.0

    grid = [[" "] * width for _ in range(height)]
    legend = []
    for i, row in enumerate(scored):
        marker = MARKERS[i % len(MARKERS)]
        col = int(round((row["p50_ms"] - x_min) / x_span * (width - 1)))
        line = height - 1 - int(round((row["accuracy"] - y_min) / y_span * (height - 1)))
        if grid[line][col] == " ":
            grid[line][col] = marker
        else:
            grid[line][min(col + 1, width - 1)] = marker
        legend.append(f"  {marker} = {row['label']}")

    out = ["accuracy"]
    for r in range(height):
        value = y_max - (y_max - y_min) * (r / (height - 1)) if height > 1 else y_max
        out.append(f"{value * 100:7.2f}% |" + "".join(grid[r]))
    out.append(" " * 8 + "+" + "-" * width)
    mid = (x_min + x_max) / 2.0
    axis = f"{x_min:.3f}".ljust(width // 2) + f"{mid:.3f}".ljust(width - width // 2 - 6) + f"{x_max:.3f}"
    out.append(" " * 9 + axis)
    out.append(" " * 9 + "p50 latency (ms, lower is better)")
    out.append("")
    out.extend(legend)
    return "\n".join(out)


def _fmt(value: float | None, spec: str = ".3f", suffix: str = "") -> str:
    if value is None:
        return "n/a"
    return f"{value:{spec}}{suffix}"


def render_report(
    matrix: dict[str, Any],
    rows: list[dict[str, Any]],
    frontier: list[dict[str, Any]],
    violations: list[dict[str, Any]],
    max_accuracy_drop_pp: float,
    png_path: str | None = None,
) -> str:
    meta = matrix["platform"]
    frontier_labels = {r["label"] for r in frontier}
    unavailable = [c for c in matrix["cells"] if not c["available"]]

    lines = [
        "# Accuracy vs latency",
        "",
        f"Generated from `{matrix['schema']}` at `{matrix['created_utc']}`.",
        "",
        "## Run context",
        "",
        f"- Platform: `{meta['system']} {meta['machine']}` "
        f"({meta.get('cpu_model') or 'unknown CPU'}, {meta.get('cpu_count')} logical cores)",
        f"- Architecture class: {'ARM' if meta.get('is_arm') else 'non-ARM'}",
        f"- Python `{meta['python_version']}`, onnxruntime `{meta['onnxruntime_version']}`, "
        f"torch `{meta['torch_version']}`",
        f"- ORT providers available: `{', '.join(meta['onnxruntime_available_providers']) or 'none'}`",
        f"- OMP_NUM_THREADS: `{meta.get('omp_num_threads') or 'unset'}`",
        f"- Benchmark: mode=`{matrix['mode']}`, batch_size={matrix['batch_size']}, "
        f"warmup={matrix['warmup']}, iters={matrix['iters']}",
        f"- Accuracy: `{matrix['dataset']}` validation set, {matrix['val_samples']} samples",
        f"- Baseline precision: `{matrix['baseline_precision']}`",
        "",
        "## Results",
        "",
        "| Precision | Backend/Device | p50 ms | p95 ms | FPS | Size MB | Accuracy | "
        "Speedup vs baseline | Size reduction | Accuracy drop (pp) | Pareto |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in sorted(rows, key=lambda r: r["p50_ms"]):
        accuracy = f"{row['accuracy'] * 100:.2f}%" if row["accuracy"] is not None else "n/a"
        lines.append(
            "| {precision} | {backend}/{device} | {p50} | {p95} | {fps} | {size} | {acc} | "
            "{speedup} | {size_red} | {drop} | {pareto} |".format(
                precision=row["precision"],
                backend=row["backend"],
                device=row["device"],
                p50=_fmt(row["p50_ms"]),
                p95=_fmt(row["p95_ms"]),
                fps=_fmt(row["fps"], ".1f"),
                size=_fmt(row["size_mb"]),
                acc=accuracy,
                speedup=_fmt(row["speedup_x"], ".2f", "x"),
                size_red=_fmt(row["size_reduction_x"], ".2f", "x"),
                drop=_fmt(row["accuracy_drop_pp"], "+.2f"),
                pareto="yes" if row["label"] in frontier_labels else "no",
            )
        )

    lines += [
        "",
        "## Pareto frontier",
        "",
        "A configuration is on the frontier when no other configuration is both at least as "
        "accurate and at least as fast. Everything off the frontier is strictly worse on both "
        "axes and should not be shipped.",
        "",
    ]
    if frontier:
        for row in sorted(frontier, key=lambda r: r["p50_ms"]):
            lines.append(
                f"- **{row['label']}** - p50 {row['p50_ms']:.3f} ms, "
                f"accuracy {row['accuracy'] * 100:.2f}%, size {row['size_mb']:.3f} MB"
            )
    else:
        lines.append("- No configuration had both latency and accuracy measured.")

    lines += [
        "",
        "## Scatter",
        "",
        "```text",
        ascii_scatter(rows),
        "```",
        "",
        "## Accuracy budget",
        "",
        f"Budget: at most **{max_accuracy_drop_pp:.2f} percentage points** of accuracy loss "
        f"against `{matrix['baseline_precision']}`.",
        "",
    ]
    if violations:
        lines.append("Status: **FAIL**")
        lines.append("")
        for v in violations:
            lines.append(
                f"- {v['label']}: drop {v['accuracy_drop_pp']:.2f} pp > "
                f"{v['max_accuracy_drop_pp']:.2f} pp"
            )
    else:
        lines.append("Status: **PASS** - every precision stayed inside the budget.")

    if unavailable:
        lines += ["", "## Unavailable configurations", ""]
        for cell in unavailable:
            lines.append(
                f"- `{cell['precision']}` on `{cell['backend_requested']}/{cell['device']}`: "
                f"{cell['error']}"
            )

    if png_path:
        lines += ["", f"Chart: `{png_path}`"]

    lines.append("")
    return "\n".join(lines)


def _maybe_save_png(rows: list[dict[str, Any]], png_path: str) -> str | None:
    """Optional matplotlib chart. Lazy import keeps matplotlib out of requirements."""
    scored = [r for r in rows if r.get("p50_ms") is not None and r.get("accuracy") is not None]
    if not scored:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping PNG chart (ASCII scatter is in the report).")
        return None

    os.makedirs(os.path.dirname(png_path) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter([r["p50_ms"] for r in scored], [r["accuracy"] * 100 for r in scored])
    for row in scored:
        ax.annotate(row["precision"], (row["p50_ms"], row["accuracy"] * 100), fontsize=8)
    front = sorted(pareto_frontier(scored), key=lambda r: r["p50_ms"])
    if len(front) > 1:
        ax.plot([r["p50_ms"] for r in front], [r["accuracy"] * 100 for r in front], linestyle="--")
    ax.set_xlabel("p50 latency (ms)")
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Accuracy vs latency")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(png_path, dpi=140)
    plt.close(fig)
    print(f"Wrote chart: {png_path}")
    return png_path


def generate_report(
    matrix_path: str = "artifacts/precision_matrix.json",
    out_md: str = "reports/accuracy_vs_latency.md",
    png_path: str = "reports/accuracy_vs_latency.png",
    max_accuracy_drop: float = 1.0,
    gate: bool = True,
) -> dict[str, Any]:
    with open(matrix_path, "r", encoding="utf-8") as f:
        matrix = json.load(f)
    validate_matrix(matrix)

    rows = build_rows(matrix)
    frontier = pareto_frontier(rows)
    violations = accuracy_budget_violations(rows, max_accuracy_drop_pp=max_accuracy_drop)

    saved_png = _maybe_save_png(rows, png_path) if png_path else None
    report = render_report(
        matrix=matrix,
        rows=rows,
        frontier=frontier,
        violations=violations,
        max_accuracy_drop_pp=max_accuracy_drop,
        png_path=saved_png,
    )

    os.makedirs(os.path.dirname(out_md) or ".", exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"Wrote report: {out_md}")

    result = {
        "matrix_path": matrix_path,
        "report_path": out_md,
        "png_path": saved_png,
        "rows": rows,
        "pareto_frontier": [r["label"] for r in frontier],
        "max_accuracy_drop_pp": max_accuracy_drop,
        "violations": violations,
    }

    if gate and violations:
        detail = ", ".join(
            f"{v['label']} drop {v['accuracy_drop_pp']:.2f}pp" for v in violations
        )
        raise SystemExit(
            f"Accuracy budget exceeded (max {max_accuracy_drop:.2f}pp): {detail}"
        )

    if gate:
        print(f"OK: all precisions within {max_accuracy_drop:.2f}pp accuracy budget")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an accuracy-vs-latency Pareto report from a precision matrix."
    )
    parser.add_argument("--matrix", default="artifacts/precision_matrix.json")
    parser.add_argument("--out", default="reports/accuracy_vs_latency.md")
    parser.add_argument("--png", default="reports/accuracy_vs_latency.png")
    parser.add_argument("--max-accuracy-drop", type=float, default=1.0)
    parser.add_argument("--gate", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_report(
        matrix_path=args.matrix,
        out_md=args.out,
        png_path=args.png,
        max_accuracy_drop=args.max_accuracy_drop,
        gate=args.gate,
    )
