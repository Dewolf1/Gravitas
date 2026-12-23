#!/usr/bin/env python3
"""Pre-registered A/B evaluation harness for Issue #81 progressive disclosure.

Compares matched baseline (full prompt/reads) vs. treatment (progressive
disclosure, scout index, task-state reminder, and input-budgeting) runs on
identical tasks and backends, validates episodes, computes solve rate (FSR),
tokens per solve, and false-completion rate (FCR), and enforces the Issue #81
keep-or-drop decision rule.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

_RUNNER_DIR = str(Path(__file__).resolve().parent)
if _RUNNER_DIR not in sys.path:
    sys.path.insert(0, _RUNNER_DIR)

from compare import compare, valid_pairs
from implementation import add_episode_options, run_episode
from metrics import aggregate
from report import write_report
from run import load_manifest, load_task, ollama_model_revision
from validate import validate_episodes


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASKS = (
    "eval/tasks/BF-001.yaml",
    "eval/tasks/BF-002.yaml",
    "eval/tasks/BF-003.yaml",
    "eval/tasks/BF-004.yaml",
    "eval/tasks/BF-005.yaml",
)
BASELINE_CONFIG = "baseline-full"
REMINDER_CONTROL_CONFIG = "control-reminder"
TREATMENT_CONFIG = "treatment-disclosure"


def _arm_specs(with_reminder_control: bool) -> list[tuple[str, bool, str]]:
    arms = [(BASELINE_CONFIG, False, "legacy")]
    if with_reminder_control:
        arms.append((REMINDER_CONTROL_CONFIG, False, "reminder"))
    arms.append((TREATMENT_CONFIG, True, "reminder"))
    return arms


def build_pre_registration(
    *,
    task_files: list[str],
    model: str,
    backend: str,
    runs_per_task: int,
    max_steps: int,
    disclosure_lines: int,
    input_budget: int,
    fixture_profile: str,
    base_url: str | None = None,
    with_reminder_control: bool = True,
) -> dict:
    """Build the pre-registered A/B protocol manifest before running inference."""
    if not task_files:
        raise ValueError("task_files must be non-empty")
    tasks = [load_task(ROOT / path if not Path(path).is_absolute() else Path(path)) for path in task_files]
    model_revision = ollama_model_revision(model, base_url=base_url) if backend == "ollama" else None
    arms = _arm_specs(with_reminder_control)
    configs = {
        config_id: {"id": config_id, "disclosure": disclosure, "prompt_style": style}
        for config_id, disclosure, style in arms
    }
    return {
        "issue": 81,
        "experiment": "weak-model-progressive-disclosure-ab",
        "backend": backend,
        "model": model,
        "model_revision": model_revision,
        "base_url": base_url,
        "task_ids": [task["task_id"] for task in tasks],
        "runs_per_task": runs_per_task,
        "with_reminder_control": bool(with_reminder_control),
        "total_planned_episodes": len(tasks) * runs_per_task * len(arms),
        "max_steps": max_steps,
        "disclosure_lines": disclosure_lines,
        "input_budget": input_budget,
        "fixture_profile": fixture_profile,
        "configurations": configs,
        "pre_registered_metrics": ["fsr", "median_tokens_per_solve", "p90_tokens_per_solve", "fcr"],
        "decision_rule": (
            "Drop progressive disclosure unless treatment improves FSR or reduces "
            "median tokens/solve on matched valid episodes without regressing FSR or FCR."
        ),
    }


def evaluate_ab_verdict(
    summary: dict,
    comparison: dict,
    *,
    baseline_config: str = BASELINE_CONFIG,
    treatment_config: str = TREATMENT_CONFIG,
    min_pairs: int = 5,
) -> dict:
    """Apply Issue #81's keep-or-drop evaluation rule to matched A/B metrics."""
    base = summary.get(baseline_config, {})
    treat = summary.get(treatment_config, {})
    base_fsr = (base.get("fsr") or {}).get("rate")
    treat_fsr = (treat.get("fsr") or {}).get("rate")
    base_tps = base.get("median_tokens_per_solve")
    treat_tps = treat.get("median_tokens_per_solve")
    base_fcr = (base.get("fcr") or {}).get("rate")
    treat_fcr = (treat.get("fcr") or {}).get("rate")
    paired_episodes = comparison.get("paired_episodes", 0)

    fsr_delta = comparison.get("fsr_delta")
    tps_delta = (
        round(treat_tps - base_tps, 4)
        if base_tps is not None and treat_tps is not None
        else None
    )
    fcr_delta = (
        round(treat_fcr - base_fcr, 4)
        if base_fcr is not None and treat_fcr is not None
        else None
    )

    if paired_episodes < min_pairs or base_fsr is None or treat_fsr is None:
        verdict = "insufficient_evidence"
        reason = f"need at least {min_pairs} valid paired episodes; observed {paired_episodes}"
    elif fcr_delta is not None and fcr_delta > 0:
        verdict = "drop"
        reason = (
            "false-completion rate worsened despite a solve-rate gain"
            if (fsr_delta or 0) > 0
            else "false-completion rate worsened without a solve-rate gain"
        )
    elif (fsr_delta or 0) < 0:
        verdict = "drop"
        reason = "disclosure reduced functional solve rate on matched pairs"
    elif (fsr_delta or 0) > 0 and (fcr_delta is None or fcr_delta <= 0):
        verdict = "candidate_keep"
        reason = "disclosure improved functional solve rate without worsening false completions"
    elif (fsr_delta or 0) == 0 and tps_delta is not None and tps_delta < 0 and (fcr_delta is None or fcr_delta <= 0):
        verdict = "candidate_keep"
        reason = "disclosure matched solve rate while reducing median tokens per solve"
    elif (fsr_delta or 0) == 0 and tps_delta is None:
        verdict = "insufficient_evidence"
        reason = "neither configuration produced solved episodes with token accounting"
    else:
        verdict = "drop"
        reason = "no solve-rate or tokens-per-solve improvement over full-context baseline"

    return {
        "verdict": verdict,
        "reason": reason,
        "paired_episodes": paired_episodes,
        "metrics": {
            "baseline_fsr": base_fsr,
            "treatment_fsr": treat_fsr,
            "fsr_delta": fsr_delta,
            "baseline_median_tokens_per_solve": base_tps,
            "treatment_median_tokens_per_solve": treat_tps,
            "tokens_per_solve_delta": tps_delta,
            "baseline_fcr": base_fcr,
            "treatment_fcr": treat_fcr,
            "fcr_delta": fcr_delta,
            "mcnemar_p": (comparison.get("mcnemar") or {}).get("two_sided_exact_p"),
            "task_sign_flip_p": (comparison.get("task_randomization") or {}).get("two_sided_p"),
            "task_randomization": comparison.get("task_randomization"),
            "bootstrap_fsr_delta_ci95": comparison.get("fsr_delta_bootstrap_ci95"),
        },
    }


def run_ab(
    *,
    task_files: list[str],
    output_dir: Path,
    model: str,
    backend: str = "ollama",
    base_url: str | None = None,
    runs_per_task: int = 1,
    max_steps: int = 12,
    disclosure_lines: int = 40,
    input_budget: int = 2400,
    fixture_profile: str = "long-context",
    include_holdout: bool = False,
    allow_paid_api: bool = False,
    min_pairs: int = 5,
    with_reminder_control: bool = True,
) -> dict:
    """Execute matched baseline vs. disclosure A/B (or 3-arm ablation) pairs and write report artifacts."""
    if backend == "gemini" and not allow_paid_api:
        raise ValueError(
            "Issue #81 forbids paid API runs without explicit authorization; "
            "use --backend ollama or pass --allow-paid-api explicitly"
        )
    if not task_files:
        raise ValueError("task_files must be non-empty")
    if type(runs_per_task) is bool or type(runs_per_task) is not int or runs_per_task < 1:
        raise ValueError("runs_per_task must be a positive integer")

    try:
        from jsonschema import Draft7Validator
    except ImportError as error:
        raise RuntimeError("jsonschema is required: pip install -r benchmarks/runner/requirements.txt") from error

    from fixtures import check_holdout

    manifest = load_manifest()
    tasks = [load_task(ROOT / path if not Path(path).is_absolute() else Path(path)) for path in task_files]
    for task in tasks:
        holdout_error = check_holdout(task["task_id"], manifest, include_holdout)
        if holdout_error:
            raise ValueError(holdout_error)

    output_dir = Path(output_dir)
    dataset_root = output_dir / "episodes"
    dataset_root.mkdir(parents=True, exist_ok=True)
    episodes_dir = Path(tempfile.mkdtemp(prefix="run-", dir=dataset_root))
    report_dir = output_dir / "report"

    pre_reg = build_pre_registration(
        task_files=task_files,
        model=model,
        backend=backend,
        runs_per_task=runs_per_task,
        max_steps=max_steps,
        disclosure_lines=disclosure_lines,
        input_budget=input_budget,
        fixture_profile=fixture_profile,
        base_url=base_url,
        with_reminder_control=with_reminder_control,
    )

    arms = _arm_specs(with_reminder_control)
    for task in tasks:
        for run_index in range(1, runs_per_task + 1):
            for config, use_disclosure, prompt_style in arms:
                episode = run_episode(
                    task,
                    model,
                    config,
                    max_steps=max_steps,
                    disclosure=use_disclosure,
                    disclosure_lines=disclosure_lines,
                    input_budget=input_budget,
                    backend=backend,
                    base_url=base_url,
                    fixture_profile=fixture_profile,
                    run_index=run_index,
                    prompt_style=prompt_style,
                )
                target = episodes_dir / f"{task['task_id']}-r{run_index}-{config}.json"
                target.write_text(json.dumps(episode, indent=2) + "\n", encoding="utf-8")

    schema = json.loads((Path(__file__).with_name("episode.schema.json")).read_text(encoding="utf-8"))
    episodes, invalid = validate_episodes(episodes_dir, schema, Draft7Validator)
    summary = aggregate(episodes)
    def compare_arms(baseline):
        comparison = compare(episodes, baseline, TREATMENT_CONFIG)
        pairs = valid_pairs(episodes, baseline, TREATMENT_CONFIG)
        paired_summary = aggregate(episode for pair in pairs for episode in pair.values())
        decision = evaluate_ab_verdict(
            paired_summary, comparison, baseline_config=baseline, min_pairs=min_pairs,
        )
        return comparison, decision

    comparison, decision = compare_arms(BASELINE_CONFIG)
    comparisons = [comparison]
    isolated_decision = None
    if with_reminder_control:
        isolated_comparison, isolated_decision = compare_arms(REMINDER_CONTROL_CONFIG)
        comparisons.append(isolated_comparison)
    report_path, csv_path = write_report(
        summary,
        comparisons,
        report_dir,
        meta={
            "dataset": str(episodes_dir),
            "invalid_episodes": invalid,
            "models": f"{model} ({backend}): {', '.join(name for name, _, _ in arms)}",
        },
        episodes=episodes,
    )
    artifact = {
        "pre_registration": pre_reg,
        "episodes_dir": str(episodes_dir),
        "invalid_episodes": invalid,
        "comparison": comparison,
        "comparisons": comparisons,
        "decision": decision,
        "isolated_disclosure_decision": isolated_decision,
        "report_path": str(report_path),
        "csv_path": str(csv_path),
    }
    (output_dir / "ab-summary.json").write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return artifact


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-file", action="append", default=[], help="Task YAML path (repeatable)")
    parser.add_argument("--model", default="qwen2.5-coder:3b")
    parser.add_argument("--runs-per-task", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=12)
    add_episode_options(
        parser,
        include_disclosure_flag=False,
        default_backend="ollama",
        default_fixture_profile="long-context",
    )
    parser.add_argument("--min-pairs", type=int, default=5)
    control_group = parser.add_mutually_exclusive_group()
    control_group.add_argument(
        "--with-reminder-control",
        dest="with_reminder_control",
        action="store_true",
        help="Include unconfounded control-reminder arm (default)",
    )
    control_group.add_argument(
        "--without-reminder-control",
        dest="with_reminder_control",
        action="store_false",
        help="Omit control-reminder arm and run only 2 arms",
    )
    parser.set_defaults(with_reminder_control=True)
    parser.add_argument("--include-holdout", action="store_true")
    parser.add_argument("--allow-paid-api", action="store_true")
    parser.add_argument("--plan-only", action="store_true", help="Emit pre-registered A/B plan without model calls")
    parser.add_argument("--output-dir", default="benchmarks/results/ab-disclosure")
    args = parser.parse_args(argv)

    task_files = args.task_file or list(DEFAULT_TASKS)
    if args.plan_only:
        plan = build_pre_registration(
            task_files=task_files,
            model=args.model,
            backend=args.backend,
            runs_per_task=args.runs_per_task,
            max_steps=args.max_steps,
            disclosure_lines=args.disclosure_lines,
            input_budget=args.input_budget,
            fixture_profile=args.fixture_profile,
            base_url=args.base_url,
            with_reminder_control=args.with_reminder_control,
        )
        print(json.dumps(plan, indent=2))
        return 0

    try:
        result = run_ab(
            task_files=task_files,
            output_dir=Path(args.output_dir),
            model=args.model,
            backend=args.backend,
            base_url=args.base_url,
            runs_per_task=args.runs_per_task,
            max_steps=args.max_steps,
            disclosure_lines=args.disclosure_lines,
            input_budget=args.input_budget,
            fixture_profile=args.fixture_profile,
            include_holdout=args.include_holdout,
            allow_paid_api=args.allow_paid_api,
            min_pairs=args.min_pairs,
            with_reminder_control=args.with_reminder_control,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(json.dumps({"error": str(error)}))
        return 2
    output = {"decision": result["decision"]}
    if result.get("isolated_disclosure_decision") is not None:
        output["isolated_disclosure_decision"] = result["isolated_disclosure_decision"]
    print(json.dumps(output if args.with_reminder_control else result["decision"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
