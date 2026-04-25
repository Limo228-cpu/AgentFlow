"""
Experiment configuration and runner for multi-mode comparison.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from evaluation.dataset import get_dataset
from evaluation.runner import EvaluationRun, run_evaluation
from evaluation.reports import save_reports
from config import get_config

logger = logging.getLogger("app")


@dataclass
class ExperimentResult:
    experiment_name: str
    run_timestamp: str
    modes_run: list[str]
    runs: dict[str, EvaluationRun] = field(default_factory=dict)
    comparison_summary: dict[str, Any] = field(default_factory=dict)


def run_experiment(
    modes: list[str] | None = None,
    experiment_name: str | None = None,
    output_dir: str | None = None,
) -> ExperimentResult:
    """Run the evaluation dataset across multiple modes and produce a comparison."""
    cfg = get_config()
    if modes is None:
        modes = cfg.evaluation.modes
    if experiment_name is None:
        experiment_name = cfg.experiment.name
    if output_dir is None:
        output_dir = cfg.evaluation.output_dir

    run_timestamp = datetime.now(timezone.utc).isoformat()
    logger.info(
        f"Experiment started: {experiment_name}",
        extra={"event": "experiment_started", "experiment_name": experiment_name, "modes": modes},
    )

    dataset = get_dataset()
    runs: dict[str, EvaluationRun] = {}

    for mode in modes:
        try:
            run = run_evaluation(
                mode=mode,
                experiment_name=experiment_name,
                dataset=dataset,
                output_dir=output_dir,
            )
            runs[mode] = run
            save_reports(run, output_dir)
        except Exception as exc:
            logger.error(f"Mode {mode} failed: {exc}", extra={"event": "experiment_mode_failed", "mode": mode})

    # Build comparison summary
    comparison: dict[str, Any] = {}
    for mode, run in runs.items():
        if run.metrics:
            for m in run.metrics.metrics:
                if m.name == "task_completion_rate":
                    comparison.setdefault("task_completion_rate", {})[mode] = m.value
                if m.name == "avg_latency_ms":
                    comparison.setdefault("avg_latency_ms", {})[mode] = m.value
                if m.name == "verification_pass_rate":
                    comparison.setdefault("verification_pass_rate", {})[mode] = m.value

    result = ExperimentResult(
        experiment_name=experiment_name,
        run_timestamp=run_timestamp,
        modes_run=modes,
        runs=runs,
        comparison_summary=comparison,
    )
    logger.info(
        f"Experiment completed: {experiment_name}",
        extra={"event": "experiment_completed", "experiment_name": experiment_name},
    )
    return result
