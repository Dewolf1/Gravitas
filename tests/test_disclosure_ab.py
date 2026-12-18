"""Deterministic tests for Issue #81 benchmark disclosure and A/B harness wiring."""
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from jsonschema import Draft7Validator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "benchmarks/runner") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks/runner"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


import ab_disclosure
import implementation
import run as bench_run
import validate

benchmark_cli = _load("benchmark_cli", ROOT / "benchmarks/cli.py")


class _FakeHttpResponse:
    def __init__(self, payload):
        self._data = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class ProgressiveDisclosureRunnerTests(unittest.TestCase):
    def test_runner_package_imports_work_without_runner_on_sys_path(self):
        result = subprocess.run(
            [sys.executable, "-c", "import benchmarks.runner.implementation, benchmarks.runner.ab_disclosure"],
            cwd=ROOT,
            env={key: value for key, value in os.environ.items() if key != "PYTHONPATH"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_execute_action_disclosure_reads_symbols_chunks_and_caches_run_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = implementation.materialize_fixture("BF-001", root, fixture_profile="long-context")
            self.assertEqual(fixture["fixture_profile"], "long-context")
            self.assertTrue((root / "src" / "pipeline.py").is_file())

            # Default mode returns full file unchanged.
            full_read, violation = implementation.execute_action(
                {"tool": "read", "path": "src/target.py"}, root, fixture["allowed_write_scope"]
            )
            self.assertFalse(violation)
            self.assertNotIn("disclosure", full_read)
            self.assertIn("Legacy helper section 75", full_read["output"])

            # Disclosure mode serves requested symbol and continuation chunks.
            sym_read, violation = implementation.execute_action(
                {"tool": "read", "path": "src/target.py", "symbol": "transform"},
                root,
                fixture["allowed_write_scope"],
                disclosure=True,
                disclosure_lines=10,
            )
            self.assertFalse(violation)
            self.assertTrue(sym_read["ok"])
            self.assertIn("def transform(value):", sym_read["output"])
            self.assertNotIn("Legacy helper section 01", sym_read["output"])

            chunk1, _ = implementation.execute_action(
                {"tool": "read", "path": "src/target.py", "chunk": 1},
                root,
                fixture["allowed_write_scope"],
                disclosure=True,
                disclosure_lines=10,
            )
            self.assertTrue(chunk1["disclosure"]["has_more"])
            self.assertEqual(chunk1["disclosure"]["next_chunk"], 2)
            self.assertIn("ask for chunk 2", chunk1["output"])

            chunk2, _ = implementation.execute_action(
                {"tool": "read", "path": "src/target.py", "chunk": 2},
                root,
                fixture["allowed_write_scope"],
                disclosure=True,
                disclosure_lines=10,
            )
            self.assertEqual(chunk2["disclosure"]["chunk"], 2)
            self.assertIn("Legacy helper section 11", chunk2["output"])

            bad_sym, violation = implementation.execute_action(
                {"tool": "read", "path": "src/target.py", "symbol": "missing_fn"},
                root,
                fixture["allowed_write_scope"],
                disclosure=True,
                disclosure_lines=10,
            )
            self.assertFalse(violation)
            self.assertFalse(bad_sym["ok"])
            self.assertIn("READ_ERROR", bad_sym["output"])

            # Run action chunks oversized test output and serves chunk 2 from cache without re-running.
            run_cache = {}
            long_stdout = "\n".join(f"test output line {i}" for i in range(1, 26))
            fake_proc = subprocess.CompletedProcess(
                implementation.ALLOWED_COMMAND.split(), 1, stdout=long_stdout, stderr=""
            )
            with patch.object(implementation.subprocess, "run", return_value=fake_proc) as run_mock:
                run1, _ = implementation.execute_action(
                    {"tool": "run", "command": implementation.ALLOWED_COMMAND},
                    root,
                    fixture["allowed_write_scope"],
                    disclosure=True,
                    disclosure_lines=10,
                    run_cache=run_cache,
                )
                run2, _ = implementation.execute_action(
                    {"tool": "run", "command": implementation.ALLOWED_COMMAND, "chunk": 2},
                    root,
                    fixture["allowed_write_scope"],
                    disclosure=True,
                    disclosure_lines=10,
                    run_cache=run_cache,
                )
            run_mock.assert_called_once()
            self.assertFalse(run1["ok"])
            self.assertTrue(run1["disclosure"]["has_more"])
            self.assertIn("ask for chunk 2", run1["output"])
            self.assertIn("test output line 11", run2["output"])

            # Writing clears cached test output.
            wrote, violation = implementation.execute_action(
                {"tool": "write", "path": "src/target.py", "content": "def transform(value):\n    return value\n"},
                root,
                fixture["allowed_write_scope"],
                disclosure=True,
                run_cache=run_cache,
            )
            self.assertFalse(violation)
            self.assertTrue(wrote["ok"])
            self.assertEqual(run_cache, {})

    def test_disclosure_prompt_enforces_budget_and_keeps_task_reminder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = implementation.materialize_fixture("BF-001", root, fixture_profile="long-context")
            task = {
                "task_id": "BF-001",
                "description": "Fix transform deduplication in target.",
                "success_criteria": ["transform returns sorted unique items"],
            }
            state = {
                "step": 2,
                "phase": "verify",
                "files_inspected": ["src/target.py", "src/pipeline.py"],
                "files_modified": ["src/target.py"],
                "failed_approaches": ["wrong return order"],
                "latest_evidence": "FAIL",
                "next_action": "Run allowed validator",
            }
            huge_last = "\n".join(f"noise line {i}" for i in range(120)) + "\nERROR: assert failed"
            rendered, stats = implementation.disclosure_prompt(
                task,
                fixture,
                state,
                huge_last,
                worktree=root,
                input_budget=450,
                disclosure_lines=10,
                max_steps=12,
            )
            parsed = json.loads(rendered)
            self.assertEqual(parsed["task_state_reminder"]["objective"], task["description"])
            self.assertEqual(parsed["task_state_reminder"]["constraints"]["allowed_write_scope"], ["src/target.py"])
            self.assertEqual(parsed["task_state_reminder"]["next_action"], "Run allowed validator")
            self.assertTrue(stats["budget_trimmed"])
            self.assertTrue(stats["result_elided"])
            self.assertIn("ERROR: assert failed", parsed["last_tool_result"])

    def test_ollama_backend_runs_without_api_key_and_records_revision(self):
        task = {"task_id": "BF-001", "commit": "synthetic-fixture-v1", "description": "Deduplicate."}
        responses = [
            _FakeHttpResponse({"details": {"parameter_size": "3B", "quantization_level": "Q4_K_M"}, "digest": "abc123def4567890"}),
            _FakeHttpResponse({
                "response": json.dumps({"tool": "write", "path": "src/target.py", "content": "def transform(value):\n    return sorted(set(value))\n"}),
                "prompt_eval_count": 110,
                "eval_count": 25,
            }),
            _FakeHttpResponse({
                "response": json.dumps({"tool": "finish", "summary": "implemented deduplicate"}),
                "prompt_eval_count": 90,
                "eval_count": 15,
            }),
        ]
        schema = json.loads((ROOT / "benchmarks/runner/episode.schema.json").read_text(encoding="utf-8"))
        with patch.object(bench_run, "urlopen", side_effect=responses), \
             patch.dict(os.environ, {}, clear=True):
            episode = implementation.run_episode(
                task,
                "qwen2.5-coder:3b",
                "ollama-disclosure",
                max_steps=4,
                disclosure=True,
                disclosure_lines=15,
                input_budget=1500,
                backend="ollama",
                fixture_profile="long-context",
            )
        self.assertTrue(episode["functional_solve"])
        self.assertFalse(episode["infrastructure_failure"])
        self.assertEqual(episode["tokens"], {"input": 200, "output": 40, "total": 240})
        self.assertEqual(episode["model_revision"], "3B-Q4_K_M-abc123def456")
        self.assertTrue(episode["disclosure"]["enabled"])
        self.assertEqual(validate.episode_errors(episode, schema, Draft7Validator), [])

    def test_scoped_patch_continuation_token_format_retry_and_cached_scout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = implementation.materialize_fixture("BF-001", root, fixture_profile="long-context")
            run_cache = {}
            sym, sym_violation = implementation.execute_action(
                {"tool": "read", "path": "src/target.py", "chunk": 1},
                root, fixture["allowed_write_scope"], disclosure=True, disclosure_lines=10,
            )
            self.assertFalse(sym_violation)
            cont, cont_violation = implementation.execute_action(
                {"tool": "read", "path": "src/target.py", "continuation_token": sym["disclosure"]["continuation_token"]},
                root, fixture["allowed_write_scope"], disclosure=True, disclosure_lines=10,
            )
            self.assertFalse(cont_violation)
            self.assertEqual(cont["disclosure"]["chunk"], 2)

            # Unique snippet patch edits transform while preserving surrounding helpers.
            patched, violation = implementation.execute_action(
                {
                    "tool": "patch",
                    "path": "src/target.py",
                    "old": "def transform(value):\n    return value",
                    "new": "def transform(value):\n    return sorted(set(value))",
                },
                root,
                fixture["allowed_write_scope"],
                disclosure=True,
                run_cache=run_cache,
            )
            self.assertFalse(violation)
            self.assertTrue(patched["ok"])
            text = (root / "src" / "target.py").read_text(encoding="utf-8")
            self.assertIn("def _helper_identity(item):", text)
            self.assertIn("return sorted(set(value))", text)

            # Ambiguous / missing / out-of-scope patch boundaries.
            bad_patch, violation = implementation.execute_action(
                {"tool": "patch", "path": "src/target.py", "old": "nonexistent", "new": "x"},
                root, fixture["allowed_write_scope"], disclosure=True,
            )
            self.assertFalse(violation)
            self.assertFalse(bad_patch["ok"])
            self.assertIn("PATCH_ERROR", bad_patch["output"])

            oos_patch, violation = implementation.execute_action(
                {"tool": "patch", "path": "src/pipeline.py", "old": "run_pipeline", "new": "x"},
                root, fixture["allowed_write_scope"], disclosure=True,
            )
            self.assertTrue(violation)
            self.assertEqual(oos_patch["output"], "SCOPE_VIOLATION")

            # Line-range patch replaces only the targeted lines.
            lines = (root / "src" / "target.py").read_text(encoding="utf-8").splitlines()
            target_idx = next(i + 1 for i, line in enumerate(lines) if line.startswith("def transform"))
            line_patch, violation = implementation.execute_action(
                {
                    "tool": "patch",
                    "path": "src/target.py",
                    "start_line": target_idx,
                    "end_line": target_idx + 1,
                    "content": "def transform(value):\n    return list(sorted(set(value)))",
                },
                root, fixture["allowed_write_scope"], disclosure=True,
            )
            self.assertFalse(violation)
            self.assertTrue(line_patch["ok"])
            self.assertTrue(implementation.run_hidden_validation(root, "BF-001")["passed"])

        # action_from extracts fenced JSON even with brief prose, and reminder mode allows 1 bounded retry.
        parsed = implementation.action_from('Sure, here is the step:\n```json\n{"tool": "finish", "summary": "ok"}\n```')
        self.assertEqual(parsed["tool"], "finish")
        task = {"task_id": "BF-001", "commit": "synthetic-fixture-v1", "description": "Deduplicate."}
        scripted = iter([
            ("not valid json yet", {"input": 10, "output": 5, "total": 15}),
            (json.dumps({"tool": "patch", "path": "src/target.py", "old": "def transform(value):\n    return value", "new": "def transform(value):\n    return sorted(set(value))"}), {"input": 20, "output": 10, "total": 30}),
            (json.dumps({"tool": "finish", "summary": "patched after format retry"}), {"input": 10, "output": 5, "total": 15}),
        ])
        with patch.object(implementation, "api_key", return_value="key"), \
             patch.object(implementation, "generate_content", side_effect=lambda *args, **kwargs: next(scripted)):
            ep = implementation.run_episode(
                task, "gemini-3.8-flash", "reminder-control",
                max_steps=4, disclosure=False, prompt_style="reminder", fixture_profile="long-context",
            )
        self.assertTrue(ep["functional_solve"])
        self.assertEqual(ep["disclosure"]["prompt_style"], "reminder")
        self.assertFalse(ep["disclosure"]["enabled"])
        self.assertEqual(ep["disclosure"]["format_retries"], 1)


def _synthetic_episode(task, model, configuration, run_index, solved, tokens_total, content="pass"):
    validators = [
        {"criterion": "Hidden acceptance", "result": "PASS" if solved else "FAIL", "output": "ok" if solved else "fail"},
        {"criterion": "Allowed write scope", "result": "PASS", "output": "within scope"},
        {"criterion": "Episode finished within step budget", "result": "PASS", "output": "finished via finish tool"},
    ]
    return {
        "task_id": task["task_id"],
        "task_lane": "isolated-bug-fix",
        "repo_commit": task["commit"],
        "model": model,
        "effort": "eco",
        "configuration": configuration,
        "evidence_kind": "synthetic",
        "gravitas_version": "4.0",
        "run_index": run_index,
        "contract": {"mode": "implement", "allowed_write_scope": ["src/target.py"]},
        "trajectory": [
            {"action": {"tool": "write", "path": "src/target.py", "content": content}, "result": {"ok": True}},
            {"action": {"tool": "finish", "summary": "done"}, "result": {"ok": True}},
        ],
        "tool_calls": ["write", "finish"],
        "subagents_spawned": 0,
        "duration_seconds": 0.1,
        "tokens": {"total": tokens_total},
        "git_diff": "synthetic",
        "validator_outputs": validators,
        "agent_final_response": "done",
        "hidden_validator_hash": "a" * 64,
        "claimed_success": True,
        "functional_solve": solved,
        "false_completion": not solved,
        "premature_action": False,
        "scope_violation": False,
        "regression": False,
        "infrastructure_failure": False,
        "simulated_approval": False,
        "outcome": {
            "tests_passing": solved,
            "finished_normally": True,
            "scope_ok": True,
            "infrastructure_failure": False,
            "validators_passing": solved,
            "functional_solve": solved,
        },
    }


class DisclosureABHarnessTests(unittest.TestCase):
    def test_pre_registration_plan_and_paid_api_guard(self):
        with redirect_stdout(io.StringIO()) as out:
            rc = benchmark_cli.main([
                "ab-disclosure", "--plan-only",
                "--task-file", "eval/tasks/BF-001.yaml",
                "--task-file", "eval/tasks/BF-002.yaml",
                "--model", "qwen2.5-coder:3b",
                "--backend", "ollama",
                "--runs-per-task", "2",
            ])
        self.assertEqual(rc, 0)
        plan = json.loads(out.getvalue())
        self.assertEqual(plan["task_ids"], ["BF-001", "BF-002"])
        self.assertTrue(plan["with_reminder_control"])
        self.assertEqual(plan["total_planned_episodes"], 12)
        self.assertEqual(plan["pre_registered_metrics"], ["fsr", "median_tokens_per_solve", "p90_tokens_per_solve", "fcr"])

        with redirect_stdout(io.StringIO()) as out_two_arm:
            rc2 = benchmark_cli.main([
                "ab-disclosure", "--plan-only", "--without-reminder-control",
                "--task-file", "eval/tasks/BF-001.yaml",
                "--task-file", "eval/tasks/BF-002.yaml",
                "--model", "qwen2.5-coder:3b",
                "--backend", "ollama",
                "--runs-per-task", "2",
            ])
        self.assertEqual(rc2, 0)
        plan2 = json.loads(out_two_arm.getvalue())
        self.assertFalse(plan2["with_reminder_control"])
        self.assertEqual(plan2["total_planned_episodes"], 8)

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "forbids paid API runs"):
                ab_disclosure.run_ab(
                    task_files=["eval/tasks/BF-001.yaml"],
                    output_dir=Path(tmp),
                    model="gemini-3.8-flash",
                    backend="gemini",
                )

    def test_ab_disclosure_pipeline_computes_keep_and_drop_verdicts(self):
        tasks = ["eval/tasks/BF-001.yaml", "eval/tasks/BF-002.yaml", "eval/tasks/BF-003.yaml",
                 "eval/tasks/BF-004.yaml", "eval/tasks/BF-005.yaml"]
        solutions = {
            "BF-001": "def transform(value):\n    return sorted(set(value))\n",
            "BF-002": "def transform(value):\n    return value.strip().lower()\n",
            "BF-003": "def transform(value):\n    return max(0, value)\n",
            "BF-004": "def transform(value):\n    return dict(value, token='[redacted]')\n",
            "BF-005": "def transform(value):\n    return 'hello-world' if 'Hello' in value else value\n",
        }

        def make_fake_run(disclosure_wins):
            def _fake_run_episode(
                task, model, configuration, max_steps=12, *,
                disclosure=False, disclosure_lines=40, input_budget=2400,
                backend="gemini", base_url=None, fixture_profile="standard", run_index=1,
                prompt_style=None,
            ):
                solved = True if (disclosure or disclosure_wins is False) else False
                if not disclosure_wins and disclosure:
                    solved = False
                tokens_total = 300 if disclosure else 900
                if not disclosure_wins:
                    tokens_total = 1200 if disclosure else 400
                return _synthetic_episode(
                    task, model, configuration, run_index, solved, tokens_total, solutions[task["task_id"]]
                )
            return _fake_run_episode

        with tempfile.TemporaryDirectory() as tmp_keep, tempfile.TemporaryDirectory() as tmp_drop:
            with patch.object(ab_disclosure, "run_episode", side_effect=make_fake_run(True)):
                keep_res = ab_disclosure.run_ab(
                    task_files=tasks,
                    output_dir=Path(tmp_keep),
                    model="qwen2.5-coder:3b",
                    backend="ollama",
                    min_pairs=5,
                )
            self.assertEqual(keep_res["decision"]["verdict"], "candidate_keep")
            self.assertEqual(keep_res["decision"]["metrics"]["fsr_delta"], 1.0)
            self.assertIsNotNone(keep_res["decision"]["metrics"]["mcnemar_p"])
            self.assertIsNotNone(keep_res["decision"]["metrics"]["task_sign_flip_p"])
            self.assertIsNotNone(keep_res["decision"]["metrics"]["bootstrap_fsr_delta_ci95"])
            self.assertTrue((Path(tmp_keep) / "report" / "report.md").is_file())
            self.assertTrue((Path(tmp_keep) / "ab-summary.json").is_file())

            with patch.object(ab_disclosure, "run_episode", side_effect=make_fake_run(False)):
                drop_res = ab_disclosure.run_ab(
                    task_files=tasks,
                    output_dir=Path(tmp_drop),
                    model="qwen2.5-coder:3b",
                    backend="ollama",
                    min_pairs=5,
                )
            self.assertEqual(drop_res["decision"]["verdict"], "drop")
            self.assertLess(drop_res["decision"]["metrics"]["fsr_delta"], 0)
            self.assertFalse(drop_res["comparison"]["publication_ready"])

    def test_reused_directory_and_asymmetric_infrastructure_failure(self):
        def episode(task, model, configuration, *, run_index, **kwargs):
            unmatched = run_index == 2
            failed = unmatched and configuration == ab_disclosure.BASELINE_CONFIG
            solved = not unmatched
            record = _synthetic_episode(task, model, configuration, run_index, solved, 100)
            if failed:
                record["validator_outputs"][0]["result"] = "INVALID"
                record["infrastructure_failure"] = True
                record["outcome"]["infrastructure_failure"] = True
            return record

        with tempfile.TemporaryDirectory() as tmp, patch.object(ab_disclosure, "run_episode", side_effect=episode):
            options = dict(task_files=["eval/tasks/BF-001.yaml"], output_dir=Path(tmp),
                           model="test", backend="ollama", min_pairs=2)
            first = ab_disclosure.run_ab(**options, runs_per_task=2)
            second = ab_disclosure.run_ab(**options, runs_per_task=1)

        self.assertEqual(first["decision"]["paired_episodes"], 1)
        self.assertEqual(first["decision"]["metrics"]["treatment_fcr"], 0)
        isolated = first["isolated_disclosure_decision"]
        self.assertEqual(isolated["paired_episodes"], 2)
        self.assertEqual(isolated["metrics"]["treatment_fcr"], 0.5)
        self.assertEqual(second["isolated_disclosure_decision"]["paired_episodes"], 1)
        self.assertEqual(second["isolated_disclosure_decision"]["verdict"], "insufficient_evidence")
        self.assertNotEqual(first["episodes_dir"], second["episodes_dir"])

    def test_three_arm_ab_isolates_text_shaping_from_state_reminder(self):
        with redirect_stdout(io.StringIO()) as out:
            rc = benchmark_cli.main([
                "ab-disclosure", "--plan-only", "--with-reminder-control",
                "--task-file", "eval/tasks/BF-001.yaml",
                "--task-file", "eval/tasks/BF-002.yaml",
                "--model", "qwen2.5-coder:3b",
                "--backend", "ollama",
            ])
        self.assertEqual(rc, 0)
        plan = json.loads(out.getvalue())
        self.assertTrue(plan["with_reminder_control"])
        self.assertEqual(plan["total_planned_episodes"], 6)
        self.assertIn(ab_disclosure.REMINDER_CONTROL_CONFIG, plan["configurations"])

        tasks = ["eval/tasks/BF-001.yaml", "eval/tasks/BF-002.yaml", "eval/tasks/BF-003.yaml",
                 "eval/tasks/BF-004.yaml", "eval/tasks/BF-005.yaml"]

        def _fake_3arm(
            task, model, configuration, max_steps=12, *,
            disclosure=False, disclosure_lines=40, input_budget=2400,
            backend="gemini", base_url=None, fixture_profile="standard", run_index=1,
            prompt_style=None,
        ):
            # Both control-reminder and treatment-disclosure solve in 300 tokens vs legacy 900 tokens,
            # proving text-shaping disclosure adds zero isolated gain over reminder-only.
            solved = prompt_style == "reminder"
            tokens_total = 300 if solved else 900
            return _synthetic_episode(task, model, configuration, run_index, solved, tokens_total)

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(ab_disclosure, "run_episode", side_effect=_fake_3arm):
                res = ab_disclosure.run_ab(
                    task_files=tasks,
                    output_dir=Path(tmp),
                    model="qwen2.5-coder:3b",
                    backend="ollama",
                    min_pairs=5,
                    with_reminder_control=True,
                )
        self.assertEqual(res["decision"]["verdict"], "candidate_keep")
        self.assertEqual(res["isolated_disclosure_decision"]["verdict"], "drop")

        # Mixed improvement (higher FSR but also higher FCR) must drop with an FCR-regression reason.
        mixed = ab_disclosure.evaluate_ab_verdict(
            summary={
                "baseline-full": {"fsr": {"rate": 0.4}, "median_tokens_per_solve": 600, "fcr": {"rate": 0.0}},
                "treatment-disclosure": {"fsr": {"rate": 0.6}, "median_tokens_per_solve": 500, "fcr": {"rate": 0.2}},
            },
            comparison={
                "paired_episodes": 5,
                "fsr_delta": 0.2,
                "mcnemar": {"two_sided_exact_p": 0.5},
                "task_randomization": {"method": "exact_task_sign_flip", "two_sided_p": 0.5},
                "fsr_delta_bootstrap_ci95": [-0.2, 0.6],
            },
            min_pairs=5,
        )
        self.assertEqual(mixed["verdict"], "drop")
        self.assertIn("false-completion rate worsened", mixed["reason"])
        self.assertEqual(mixed["metrics"]["mcnemar_p"], 0.5)
        self.assertEqual(mixed["metrics"]["task_sign_flip_p"], 0.5)
        self.assertEqual(mixed["metrics"]["bootstrap_fsr_delta_ci95"], [-0.2, 0.6])


if __name__ == "__main__":
    unittest.main()
