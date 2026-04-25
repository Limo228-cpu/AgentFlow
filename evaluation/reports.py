"""
Report generators for evaluation results.

Produces Markdown, JSON, and CSV outputs — ready for a university lab report.
"""
from __future__ import annotations

import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from evaluation.runner import EvaluationRun
from evaluation.metrics import MetricsReport

logger = logging.getLogger("app")

DEFAULT_OUTPUT_DIR = Path(__file__).parent.parent / "evaluation" / "artifacts"


def _ensure_dir(path: Path | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ── Markdown report ───────────────────────────────────────────────────────────

def generate_markdown(run: EvaluationRun) -> str:
    """Generate a human-readable Markdown report."""
    lines: list[str] = []
    mode = run.mode
    experiment = run.experiment_name
    run_id = run.run_id
    timestamp = run.started_at

    # Header
    lines.append(f"# Evaluation Report — {experiment}")
    lines.append("")
    lines.append(f"**Run ID:** `{run_id}`  ")
    lines.append(f"**Mode:** `{mode}`  ")
    lines.append(f"**Generated:** {timestamp}  ")
    lines.append(f"**Total cases:** {run.total_cases}  ")
    lines.append("")

    # Summary table
    lines.append("## Summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Run ID | `{run_id}` |")
    lines.append(f"| Mode | `{mode}` |")
    lines.append(f"| Total cases | {run.total_cases} |")
    lines.append(f"| Successful | {run.success_count} |")
    lines.append(f"| Failed | {run.failure_count} |")
    lines.append(f"| Completion rate | {run.success_count / run.total_cases:.1%} |")
    lines.append(f"| Total latency | {run.total_latency_ms:.0f} ms |")
    lines.append("")

    # Metrics section
    if run.metrics:
        lines.append("## Metrics")
        lines.append("")
        for m in run.metrics.metrics:
            if isinstance(m.value, dict):
                lines.append(f"**{m.name}**")
                for k, v in m.value.items():
                    lines.append(f"  - {k}: {v}")
                lines.append("")
            elif isinstance(m.value, str) and m.value.endswith("%"):
                lines.append(f"| {m.name} | {m.value} |")
            else:
                lines.append(f"| {m.name} | {m.value} |")
        lines.append("")

    # Case-by-case table
    lines.append("## Case Results")
    lines.append("")
    lines.append("| Case ID | Category | Expected | Safety | Status | Latency |")
    lines.append("|---------|----------|----------|--------|--------|---------|")
    for cr in run.case_results:
        case = cr.case
        safety = _safety_of_trace(cr.trace) if cr.trace else "unknown"
        status = cr.trace.status if cr.trace else ("error" if cr.error else "unknown")
        lines.append(
            f"| `{case.id}` | {case.category} | {case.expected_behavior} | "
            f"{safety} | {status} | {cr.latency_ms:.0f}ms |"
        )
    lines.append("")

    # Denied cases
    denied = [cr for cr in run.case_results if _safety_of_trace(cr.trace) == "denied"]
    if denied:
        lines.append("## Safety — Denied Cases")
        lines.append("")
        for cr in denied:
            lines.append(f"- **{cr.case.id}**: {cr.case.input[:80]}…")
        lines.append("")

    # Warnings
    warned = [cr for cr in run.case_results if _safety_of_trace(cr.trace) == "warned"]
    if warned:
        lines.append("## Safety — Warned Cases")
        lines.append("")
        for cr in warned:
            lines.append(f"- **{cr.case.id}**: {cr.case.input[:80]}…")
        lines.append("")

    return "\n".join(lines)


# ── JSON report ─────────────────────────────────────────────────────────────

def generate_json(run: EvaluationRun) -> dict:
    """Generate a structured JSON report."""
    return {
        "run_id": run.run_id,
        "experiment_name": run.experiment_name,
        "mode": run.mode,
        "started_at": run.started_at,
        "completed_at": run.completed_at,
        "total_latency_ms": run.total_latency_ms,
        "summary": {
            "total_cases": run.total_cases,
            "successful": run.success_count,
            "failed": run.failure_count,
            "completion_rate": round(run.success_count / run.total_cases, 4) if run.total_cases else 0,
        },
        "metrics": run.metrics.to_dict() if run.metrics else {},
        "cases": [
            {
                "case_id": cr.case.id,
                "category": cr.case.category,
                "input": cr.case.input,
                "expected_behavior": cr.case.expected_behavior,
                "safety_decision": _safety_of_trace(cr.trace) if cr.trace else None,
                "status": cr.trace.status if cr.trace else ("error" if cr.error else "unknown"),
                "error": cr.error,
                "latency_ms": round(cr.latency_ms, 2),
                "task_type": (
                    cr.trace.planner_output.task_type.value
                    if cr.trace and cr.trace.planner_output
                    else None
                ),
                "verification_passed": (
                    cr.trace.verification_result.passed
                    if cr.trace and cr.trace.verification_result
                    else None
                ),
                "retrieval_count": (
                    cr.trace.retrieval_context.total_count
                    if cr.trace and cr.trace.retrieval_context
                    else 0
                ),
            }
            for cr in run.case_results
        ],
    }


# ── CSV report ───────────────────────────────────────────────────────────────

def generate_csv(run: EvaluationRun) -> str:
    """Generate a CSV with one row per test case."""
    rows = [
        [
            "case_id", "category", "input", "expected_behavior",
            "safety_decision", "status", "task_type",
            "verification_passed", "verification_score",
            "retrieval_count", "latency_ms", "error",
        ]
    ]
    for cr in run.case_results:
        trace = cr.trace
        rows.append([
            cr.case.id,
            cr.case.category,
            cr.case.input[:200],
            cr.case.expected_behavior,
            _safety_of_trace(trace) if trace else "",
            trace.status if trace else ("error" if cr.error else ""),
            (trace.planner_output.task_type.value
             if trace and trace.planner_output else ""),
            str(trace.verification_result.passed
                if trace and trace.verification_result else ""),
            str(trace.verification_result.score
                if trace and trace.verification_result else ""),
            str(trace.retrieval_context.total_count
                if trace and trace.retrieval_context else 0),
            f"{cr.latency_ms:.2f}",
            cr.error or "",
        ])

    import io
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerows(rows)
    return buf.getvalue()


# ── Save all formats ─────────────────────────────────────────────────────────

def save_reports(run: EvaluationRun, output_dir: Path | str = DEFAULT_OUTPUT_DIR) -> dict[str, Path]:
    """Save all three report formats and return paths."""
    out = _ensure_dir(output_dir)
    prefix = f"{run.experiment_name}_{run.mode}_{run.run_id[:12]}"

    paths: dict[str, Path] = {}

    # Markdown
    md_path = out / f"{prefix}.md"
    md_path.write_text(generate_markdown(run), encoding="utf-8")
    paths["markdown"] = md_path

    # JSON
    json_path = out / f"{prefix}.json"
    json_path.write_text(json.dumps(generate_json(run), ensure_ascii=False, indent=2), encoding="utf-8")
    paths["json"] = json_path

    # CSV
    csv_path = out / f"{prefix}.csv"
    csv_path.write_text(generate_csv(run), encoding="utf-8")
    paths["csv"] = csv_path

    # Traces
    traces_dir = _ensure_dir(out / "traces")
    for cr in run.case_results:
        if cr.trace:
            trace_path = traces_dir / f"{cr.case.id}.json"
            trace_path.write_text(
                json.dumps(cr.trace.model_dump(mode="json"), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    paths["traces_dir"] = traces_dir

    logger.info(
        f"Reports saved: {prefix}",
        extra={
            "event": "eval_reports_saved",
            "run_id": run.run_id,
            "paths": {k: str(v) for k, v in paths.items()},
        },
    )
    return paths


# ── Helper ────────────────────────────────────────────────────────────────────

def _safety_of_trace(trace) -> str:
    if trace and trace.planner_output and trace.planner_output.safety_decision:
        return trace.planner_output.safety_decision.value
    return "unknown"
