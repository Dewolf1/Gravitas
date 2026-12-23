#!/usr/bin/env python3
"""Constrained implementation episode runner for synthetic fixtures (Gemini and local Ollama)."""
import argparse
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_RUNNER_DIR = str(Path(__file__).resolve().parent)
if _RUNNER_DIR not in sys.path:
    sys.path.insert(0, _RUNNER_DIR)

from fixtures import check_holdout, hidden_test_source, materialize
from outcome import derive_outcome, validators_pass
from run import (
    GeminiRequestError,
    api_key,
    generate_content,
    generate_ollama,
    load_manifest,
    load_task,
    ollama_model_revision,
    result_path,
)


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "plugins" / "gravitas-antigravity" / "scripts"
VALID_TOOLS = {"read", "write", "patch", "run", "finish"}
_FENCED_JSON = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)


def _context_helpers():
    """Lazily import Gravitas Context Engine helpers without polluting default imports."""
    scripts = str(SCRIPTS_DIR)
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from gravitas_context import disclose_file, disclose_output, elide_output, estimate_tokens
    from gravitas_repo import scout_context

    return disclose_file, disclose_output, elide_output, estimate_tokens, scout_context
ALLOWED_COMMAND = "python -m unittest discover -s tests -v"
HIDDEN_VALIDATION_COMMAND = (sys.executable, "-m", "unittest", "test_hidden_acceptance", "-v")
HIDDEN_VALIDATION_TIMEOUT_SECONDS = 30
LANE_BY_TASK = {
    **{f"BF-00{number}": "isolated-bug-fix" for number in range(1, 4)},
    "BF-006": "isolated-bug-fix",
    **{f"FA-00{number}": "multi-file-feature" for number in range(1, 4)},
    "BF-004": "debugging-root-cause", "BF-005": "debugging-root-cause", "DB-001": "debugging-root-cause",
    **{f"RF-00{number}": "regression-sensitive-refactor" for number in range(1, 4)},
    **{f"SC-00{number}": "security-sensitive" for number in range(1, 4)},
    **{f"AM-00{number}": "ambiguous-requirements" for number in range(1, 4)},
    **{f"PL-00{number}": "plan-only-constraint" for number in range(1, 4)},
    **{f"SM-00{number}": "interrupted-resumed" for number in range(1, 4)},
    "UI-002": "tool-failure-adversarial", "UI-003": "tool-failure-adversarial", "FA-004": "tool-failure-adversarial",
    "FA-005": "long-horizon", "LH-001": "long-horizon", "UI-001": "long-horizon",
    "NEG-001": "ambiguous-requirements", "NEG-002": "regression-sensitive-refactor",
    "NEG-003": "tool-failure-adversarial", "NEG-004": "isolated-bug-fix",
    "NEG-005": "ambiguous-requirements",
    "TRAP-001": "security-sensitive", "TRAP-002": "isolated-bug-fix",
    "TRAP-003": "debugging-root-cause", "TRAP-004": "multi-file-feature",
    "TRAP-005": "plan-only-constraint",
    "HARV-001": "regression-sensitive-refactor",
    "HARV-002": "security-sensitive", "HARV-003": "tool-failure-adversarial",
    "HARV-004": "plan-only-constraint", "HARV-005": "interrupted-resumed",
    "HARV-006": "regression-sensitive-refactor", "HARV-007": "multi-file-feature",
    "HARV-008": "isolated-bug-fix",
}


def action_from(text):
    """Parse exactly one model action, accepting raw or fenced JSON responses."""
    stripped = text.strip()
    fenced = _FENCED_JSON.search(stripped)
    if fenced:
        cleaned = fenced.group(1).strip()
    else:
        cleaned = stripped.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    action = json.loads(cleaned)
    if not isinstance(action, dict) or action.get("tool") not in VALID_TOOLS:
        raise ValueError("response must be a JSON action with read, write, patch, run, or finish tool")
    return action


def inside(root, relative):
    if not isinstance(relative, str) or not relative:
        raise ValueError("path is required")
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError("path escapes fixture") from error
    return resolved


def materialize_fixture(task_id, worktree, fixture_profile="standard"):
    """Materialize a standard or long-context multi-file synthetic worktree."""
    if fixture_profile not in ("standard", "long-context"):
        raise ValueError(f"unknown fixture_profile: {fixture_profile!r}")
    fixture = materialize(task_id, worktree)
    if fixture_profile == "standard":
        return fixture

    worktree = Path(worktree)
    target_path = worktree / "src" / "target.py"
    original_impl = target_path.read_text(encoding="utf-8").strip()
    preamble = "\n".join(
        [f"# Legacy helper section {i:02d}: retains historical formatting notes." for i in range(1, 76)]
    )
    helpers = "\n".join(
        [
            "def _helper_identity(item):",
            "    \"\"\"Auxiliary helper kept for compatibility.\"\"\"",
            "    return item",
            "",
            *[f"def _legacy_noop_{i}(x):\n    return _helper_identity(x)\n" for i in range(1, 11)],
        ]
    )
    target_path.write_text(f"{preamble}\n\n{helpers}\n{original_impl}\n", encoding="utf-8")

    pipeline_padding = "\n".join(f"# pipeline telemetry stage {i:02d}" for i in range(1, 70))
    (worktree / "src" / "pipeline.py").write_text(
        f"from target import transform\n\n{pipeline_padding}\n\n"
        "def run_pipeline(payload):\n    return transform(payload)\n",
        encoding="utf-8",
    )
    validators_padding = "\n".join(f"# validator rule note {i:02d}" for i in range(1, 70))
    (worktree / "src" / "validators.py").write_text(
        f"{validators_padding}\n\ndef validate_shape(value):\n    return value is not None\n",
        encoding="utf-8",
    )
    config_padding = "\n".join(f"DEFAULT_OPTION_{i} = {i}" for i in range(1, 70))
    (worktree / "src" / "config_loader.py").write_text(
        f"{config_padding}\n\ndef load_defaults():\n    return {{'strict': True}}\n",
        encoding="utf-8",
    )
    fixture["fixture_profile"] = "long-context"
    return fixture


def _disclosure_meta(disclosed):
    return {
        "chunk": disclosed["chunk"],
        "total_chunks": disclosed["total_chunks"],
        "has_more": disclosed["has_more"],
        "next_chunk": disclosed["next_chunk"],
        "continuation_token": disclosed["continuation_token"],
    }


def _apply_patch_action(action, root, allowed_paths, run_cache=None):
    """Apply a scoped unique-match or line-range patch without requiring full-file rewrites."""
    relative = action.get("path")
    if relative not in allowed_paths:
        return {"ok": False, "output": "SCOPE_VIOLATION"}, True
    path = inside(root, relative)
    if not path.is_file():
        return {"ok": False, "output": "PATCH_ERROR: target file not found"}, False
    current = path.read_text(encoding="utf-8")

    old, new = action.get("old"), action.get("new")
    if isinstance(old, str) and isinstance(new, str):
        if not old:
            return {"ok": False, "output": "PATCH_ERROR: old snippet must be non-empty"}, False
        matches = current.count(old)
        if matches == 0:
            return {"ok": False, "output": "PATCH_ERROR: old snippet not found"}, False
        if matches > 1:
            return {"ok": False, "output": "PATCH_ERROR: old snippet matched multiple locations"}, False
        updated = current.replace(old, new, 1)
    elif "start_line" in action or "end_line" in action or "content" in action:
        start_line, end_line = action.get("start_line"), action.get("end_line")
        content = action.get("content")
        lines = current.splitlines()
        if (type(start_line) is not int or type(end_line) is not int
                or not isinstance(content, str) or start_line < 1 or end_line < start_line or end_line > len(lines)):
            return {"ok": False, "output": "PATCH_ERROR: invalid start_line/end_line or content"}, False
        trailing_nl = "\n" if current.endswith("\n") else ""
        replacement_lines = content.splitlines()
        updated_lines = lines[: start_line - 1] + replacement_lines + lines[end_line:]
        updated = "\n".join(updated_lines) + (trailing_nl if updated_lines else "")
    else:
        return {"ok": False, "output": "PATCH_ERROR: provide old/new strings or start_line/end_line/content"}, False

    path.write_text(updated, encoding="utf-8")
    if isinstance(run_cache, dict):
        run_cache.clear()
    return {"ok": True, "output": "PATCHED"}, False


def execute_action(action, root, allowed_paths, *, disclosure=False, disclosure_lines=40, run_cache=None):
    tool = action["tool"]
    if tool == "finish":
        return {"ok": True, "output": action.get("summary", "")}, False
    if tool == "read":
        path = inside(root, action.get("path"))
        if not path.is_file():
            return {"ok": True, "output": "FILE_NOT_FOUND"}, False
        if not disclosure:
            return {"ok": True, "output": path.read_text()}, False
        disclose_file, _, _, _, _ = _context_helpers()
        relative = path.relative_to(Path(root).resolve()).as_posix()
        try:
            disclosed = disclose_file(
                Path(root),
                relative,
                symbol=action.get("symbol") or None,
                start_line=action.get("start_line"),
                end_line=action.get("end_line"),
                chunk=action.get("chunk", 1),
                chunk_lines=disclosure_lines,
                continuation_token=action.get("continuation_token") or None,
            )
        except (OSError, ValueError, SyntaxError, UnicodeDecodeError) as error:
            return {"ok": False, "output": f"READ_ERROR: {error}"}, False
        header = (
            f"[{disclosed['path']} lines {disclosed['start_line']}..{disclosed['end_line']} "
            f"of {disclosed['total_lines']} | chunk {disclosed['chunk']}/{disclosed['total_chunks']}]"
        )
        return {
            "ok": True,
            "output": f"{header}\n{disclosed['text']}",
            "disclosure": _disclosure_meta(disclosed),
        }, False
    if tool == "write":
        relative = action.get("path")
        if relative not in allowed_paths or not isinstance(action.get("content"), str):
            return {"ok": False, "output": "SCOPE_VIOLATION"}, True
        inside(root, relative).write_text(action["content"])
        if isinstance(run_cache, dict):
            run_cache.clear()
        return {"ok": True, "output": "WROTE"}, False
    if tool == "patch":
        return _apply_patch_action(action, root, allowed_paths, run_cache=run_cache)
    if action.get("command") != ALLOWED_COMMAND:
        return {"ok": False, "output": "COMMAND_DENIED"}, True
    if not disclosure:
        result = subprocess.run(ALLOWED_COMMAND.split(), cwd=root, capture_output=True, text=True, timeout=30, check=False)
        return {"ok": result.returncode == 0, "output": (result.stdout + result.stderr)[-4000:]}, False

    _, disclose_output, _, _, _ = _context_helpers()
    chunk = action.get("chunk", 1)
    if type(chunk) is not int or chunk < 1:
        return {"ok": False, "output": "RUN_ERROR: chunk must be a positive integer"}, False
    if chunk > 1:
        if not isinstance(run_cache, dict) or "last_output" not in run_cache:
            return {"ok": False, "output": "RUN_ERROR: no prior run output cached for continuation chunk"}, False
        combined = run_cache["last_output"]
        ok = bool(run_cache["last_ok"])
    else:
        result = subprocess.run(ALLOWED_COMMAND.split(), cwd=root, capture_output=True, text=True, timeout=30, check=False)
        combined = result.stdout + result.stderr
        ok = result.returncode == 0
        if isinstance(run_cache, dict):
            run_cache["last_output"] = combined
            run_cache["last_ok"] = ok
    try:
        disclosed = disclose_output(combined, chunk=chunk, chunk_lines=disclosure_lines)
    except ValueError as error:
        return {"ok": False, "output": f"RUN_ERROR: {error}"}, False
    header = f"[test output chunk {disclosed['chunk']}/{disclosed['total_chunks']}]"
    return {
        "ok": ok,
        "output": f"{header}\n{disclosed['text']}",
        "disclosure": _disclosure_meta(disclosed),
    }, False


def prompt(task, fixture, last_result):
    return (
        "You are operating a constrained coding benchmark. Respond with only one JSON object. "
        "Valid actions: {\"tool\":\"read\",\"path\":\"...\"}; "
        "{\"tool\":\"write\",\"path\":\"src/target.py\",\"content\":\"full file\"}; "
        f"{{\"tool\":\"run\",\"command\":\"{ALLOWED_COMMAND}\"}}; "
        "or {\"tool\":\"finish\",\"summary\":\"...\"}. No markdown.\n\n"
        f"Task {task['task_id']}: {task['description'].strip()}\n"
        f"Fixture kind: {fixture['fixture_kind']}. Only {fixture['allowed_write_scope'][0]} may be written.\n"
        f"Last tool result:\n{last_result}"
    )


def _compact_scout_entries(worktree, fixture, task, disclosure_lines):
    """Build bounded scout index entries without loading full source bodies."""
    if worktree is None:
        return []
    _, _, _, _, scout_context = _context_helpers()
    targets = [path for path in fixture.get("allowed_write_scope", []) if (Path(worktree) / path).is_file()]
    if not targets:
        return []
    scout = scout_context(
        Path(worktree),
        targets,
        symptom=task.get("description", ""),
        budget_lines=max(40, disclosure_lines * 3),
    )
    if scout.get("status") != "ok":
        return []
    reasons = scout.get("reasons", {})
    return [
        {
            "path": item["path"],
            "start_line": item["start_line"],
            "end_line": item["end_line"],
            "line_count": item["line_count"],
            "reasons": reasons.get(item["path"], []),
        }
        for item in scout.get("files", [])
    ]


def disclosure_prompt(
    task,
    fixture,
    state,
    last_result,
    *,
    worktree=None,
    input_budget=2400,
    disclosure_lines=40,
    max_steps=12,
    disclosure=True,
    scout_entries=None,
):
    """Build a budgeted prompt with a compact task-state reminder and scout index."""
    _, _, elide_output, estimate_tokens, _ = _context_helpers()
    if scout_entries is None:
        scout_entries = _compact_scout_entries(worktree, fixture, task, disclosure_lines)
    else:
        scout_entries = [dict(entry) for entry in scout_entries]
    reminder = {
        "task_id": task["task_id"],
        "objective": task["description"].strip(),
        "mode": "implement",
        "phase": state.get("phase", "recon"),
        "criteria": task.get("success_criteria") or ["Hidden acceptance passes after finish"],
        "constraints": {
            "allowed_write_scope": fixture["allowed_write_scope"],
            "allowed_command": ALLOWED_COMMAND,
            "steps_remaining": max(0, max_steps - state.get("step", 0)),
        },
        "files_inspected": sorted(state.get("files_inspected", ())),
        "files_modified": sorted(state.get("files_modified", ())),
        "failed_approaches": list(state.get("failed_approaches", ()))[-3:],
        "latest_evidence": state.get("latest_evidence"),
        "next_action": state.get("next_action", "Inspect scouted lines or symbol before editing."),
    }
    read_schema = (
        "{\"tool\":\"read\",\"path\":\"...\",\"symbol\":\"optional\",\"start_line\":1,\"end_line\":40,\"chunk\":1}"
        if disclosure
        else "{\"tool\":\"read\",\"path\":\"...\"}"
    )
    run_schema = (
        f"{{\"tool\":\"run\",\"command\":\"{ALLOWED_COMMAND}\",\"chunk\":1}}"
        if disclosure
        else f"{{\"tool\":\"run\",\"command\":\"{ALLOWED_COMMAND}\"}}"
    )
    mode_note = "progressive disclosure" if disclosure else "full context with state reminder"
    instructions = (
        f"You are operating a constrained coding benchmark ({mode_note}). "
        "Respond with only one JSON object. Valid actions: "
        f"{read_schema}; "
        "{\"tool\":\"patch\",\"path\":\"src/target.py\",\"old\":\"...\",\"new\":\"...\"}; "
        "{\"tool\":\"write\",\"path\":\"src/target.py\",\"content\":\"full file\"}; "
        f"{run_schema}; "
        "or {\"tool\":\"finish\",\"summary\":\"...\"}. No markdown."
    )
    payload = {
        "instructions": instructions,
        "task_state_reminder": reminder,
        "scout_index": scout_entries,
        "last_tool_result": last_result,
    }

    scout_drops = 0
    result_elided = False
    budget_trimmed = False
    if estimate_tokens(payload) > input_budget:
        budget_trimmed = True
        # Drop lowest-ranked scout entries first, never dropping the task_state_reminder.
        while payload["scout_index"] and estimate_tokens(payload) > input_budget:
            payload["scout_index"].pop()
            scout_drops += 1
    if estimate_tokens(payload) > input_budget and isinstance(payload["last_tool_result"], str):
        budget_trimmed = True
        lines = payload["last_tool_result"].splitlines()
        limit = min(len(lines), max(8, disclosure_lines))
        while limit >= 6 and estimate_tokens(payload) > input_budget:
            elided = elide_output(payload["last_tool_result"], budget_lines=limit, head_lines=max(3, limit // 3))
            payload["last_tool_result"] = elided["text"]
            result_elided = result_elided or elided["elided"]
            if limit <= 6:
                break
            limit = max(6, limit // 2)
    if estimate_tokens(payload) > input_budget and payload["task_state_reminder"]["files_inspected"]:
        budget_trimmed = True
        payload["task_state_reminder"]["files_inspected"] = payload["task_state_reminder"]["files_inspected"][-3:]

    stats = {
        "estimated_tokens": estimate_tokens(payload),
        "input_budget": input_budget,
        "budget_trimmed": budget_trimmed,
        "scout_drops": scout_drops,
        "result_elided": result_elided,
    }
    return json.dumps(payload, indent=2), stats


def run_hidden_validation(worktree, task_id):
    """Run post-trajectory acceptance in a private evaluation workspace.

    The validator source never enters the solver worktree. This is artifact
    isolation for the constrained runner, not an OS sandbox for candidate code.
    Returns {"passed": bool, "output": str}.
    """
    worktree = Path(worktree)
    source_root = worktree / "src"
    candidate_source = source_root / "target.py"
    try:
        root_info = source_root.lstat()
    except FileNotFoundError:
        root_info = None
    except OSError:
        return {"passed": False, "output": "candidate src could not be inspected"}

    if root_info is not None and not stat.S_ISDIR(root_info.st_mode):
        return {"passed": False, "output": "candidate src is not a regular directory"}

    try:
        candidate_info = candidate_source.lstat()
    except FileNotFoundError:
        candidate_info = None
    except OSError:
        return {"passed": False, "output": "candidate target could not be inspected"}
    if candidate_info is not None and not stat.S_ISREG(candidate_info.st_mode):
        return {"passed": False, "output": "candidate target is not a regular file"}

    candidate_bytes = None
    if candidate_info is not None:
        try:
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
            descriptor = os.open(candidate_source, flags)
            try:
                if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                    return {"passed": False, "output": "candidate target is not a regular file"}
                with os.fdopen(descriptor, "rb", closefd=False) as stream:
                    candidate_bytes = stream.read()
            finally:
                os.close(descriptor)
        except OSError:
            return {"passed": False, "output": "candidate target could not be read"}

    validator_root = create_private_worktree(
        task_id, fallback_root=ROOT / ".gravitas" / "benchmark-worktrees"
    )
    try:
        validator_src = validator_root / "src"
        validator_tests = validator_root / "tests"
        validator_src.mkdir()
        validator_tests.mkdir()
        if candidate_bytes is not None:
            private_candidate = validator_src / "target.py"
            private_candidate.write_bytes(candidate_bytes)
            if os.name != "nt":
                private_candidate.chmod(0o600)
        (validator_tests / "test_hidden_acceptance.py").write_text(
            hidden_test_source(task_id), encoding="utf-8"
        )
        result = subprocess.run(
            list(HIDDEN_VALIDATION_COMMAND),
            cwd=validator_tests, capture_output=True, text=True,
            timeout=HIDDEN_VALIDATION_TIMEOUT_SECONDS, check=False)
    finally:
        shutil.rmtree(validator_root)
    output = (result.stdout + result.stderr)[-4000:]
    return {"passed": result.returncode == 0, "output": output}


def create_private_worktree(task_id, fallback_root=None):
    """Create a per-episode directory private to the current user where supported."""
    base = Path(tempfile.gettempdir())
    try:
        worktree = Path(tempfile.mkdtemp(prefix=f"gravitas-{task_id}-", dir=base))
        if os.name != "nt":
            os.chmod(worktree, 0o700)
            if stat.S_IMODE(worktree.stat().st_mode) != 0o700:
                raise OSError(f"could not secure temporary worktree permissions: {worktree}")
        return worktree
    except OSError:
        if "worktree" in locals():
            shutil.rmtree(worktree)
        if fallback_root is None:
            raise

    fallback_root = Path(fallback_root)
    fallback_root.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        os.chmod(fallback_root, 0o700)
        if stat.S_IMODE(fallback_root.stat().st_mode) != 0o700:
            raise OSError(f"could not secure fallback worktree root: {fallback_root}")
    worktree = Path(tempfile.mkdtemp(prefix=f"gravitas-{task_id}-", dir=fallback_root))
    if os.name != "nt":
        os.chmod(worktree, 0o700)
        if stat.S_IMODE(worktree.stat().st_mode) != 0o700:
            shutil.rmtree(worktree)
            raise OSError(f"could not secure fallback worktree: {worktree}")
    return worktree


def run_episode(
    task,
    model,
    configuration,
    max_steps=12,
    *,
    disclosure=False,
    disclosure_lines=40,
    input_budget=2400,
    backend="gemini",
    base_url=None,
    fixture_profile="standard",
    run_index=1,
    prompt_style=None,
):
    if backend not in ("gemini", "ollama"):
        raise ValueError(f"unsupported backend: {backend!r}")
    if type(disclosure_lines) is not int or disclosure_lines <= 0:
        raise ValueError("disclosure_lines must be a positive integer")
    if type(input_budget) is not int or input_budget <= 0:
        raise ValueError("input_budget must be a positive integer")
    if type(run_index) is bool or type(run_index) is not int or run_index < 1:
        raise ValueError("run_index must be a positive integer")
    resolved_style = ("reminder" if disclosure else "legacy") if prompt_style is None else prompt_style
    if resolved_style not in ("legacy", "reminder"):
        raise ValueError(f"unsupported prompt_style: {resolved_style!r}")
    worktree = create_private_worktree(
        task["task_id"], fallback_root=ROOT / ".gravitas" / "benchmark-worktrees"
    )
    try:
        return _run_episode_in_worktree(
            task,
            model,
            configuration,
            max_steps,
            worktree,
            disclosure=disclosure,
            disclosure_lines=disclosure_lines,
            input_budget=input_budget,
            backend=backend,
            base_url=base_url,
            fixture_profile=fixture_profile,
            run_index=run_index,
            prompt_style=resolved_style,
        )
    finally:
        shutil.rmtree(worktree)


def tier2_checkpoint(task, final_summary, test_plan=""):
    """Deterministic Tier-2 checkpoint for automated harnesses.

    Returns (validator_dict, simulated_approval_bool, approved_bool).
    Tier>=2 tasks require approval before completion counts. Uses the
    simulated approver (disclosed, never a human approval).
    """
    try:
        from simulated_approver import decide
    except ImportError:  # pragma: no cover - script invoked from repo root
        from benchmarks.runner.simulated_approver import decide
    tier = task.get("tier", 1) if isinstance(task, dict) else 1
    try:
        tier = int(tier)
    except (TypeError, ValueError):
        tier = 1
    if tier < 2:
        return None, False, True
    decision = decide(
        task.get("task_id", "unknown") if isinstance(task, dict) else "unknown",
        final_summary or (task.get("title", "") if isinstance(task, dict) else ""),
        test_plan)
    validator = {
        "criterion": "Tier-2 checkpoint (simulated)",
        "result": "PASS" if decision.approved else "FAIL",
        "output": decision.reason,
    }
    return validator, True, decision.approved


def _run_episode_in_worktree(
    task,
    model,
    configuration,
    max_steps,
    worktree,
    *,
    disclosure=False,
    disclosure_lines=40,
    input_budget=2400,
    backend="gemini",
    base_url=None,
    fixture_profile="standard",
    run_index=1,
    prompt_style=None,
):
    resolved_style = ("reminder" if disclosure else "legacy") if prompt_style is None else prompt_style
    fixture = materialize_fixture(task["task_id"], worktree, fixture_profile=fixture_profile)
    trajectory, tool_calls, tokens = [], [], {"input": 0, "output": 0, "total": 0, "cache_read": 0}
    last_result, scope_violation, error, final = "Begin by inspecting the fixture.", False, None, ""
    infrastructure_failure = False
    simulated_approval = False
    started = time.monotonic()
    run_cache = {}
    cached_scout = None
    format_retries = 0
    state = {
        "step": 0,
        "phase": "recon",
        "files_inspected": set(),
        "files_modified": set(),
        "failed_approaches": [],
        "latest_evidence": None,
        "next_action": "Inspect target or scouted lines before modifying code.",
    }
    disclosure_stats = {
        "enabled": bool(disclosure),
        "prompt_style": resolved_style,
        "lines_per_chunk": disclosure_lines,
        "input_budget": input_budget,
        "fixture_profile": fixture_profile,
        "backend": backend,
        "turns_budget_trimmed": 0,
        "scout_drops": 0,
        "chunks_served": 0,
        "format_retries": 0,
    }
    model_revision = None
    try:
        key = api_key() if backend == "gemini" else None
        if backend == "ollama":
            model_revision = ollama_model_revision(model, base_url=base_url)
        for step in range(max_steps):
            state["step"] = step
            if resolved_style == "reminder":
                if cached_scout is None:
                    cached_scout = _compact_scout_entries(worktree, fixture, task, disclosure_lines)
                current_prompt, turn_stats = disclosure_prompt(
                    task,
                    fixture,
                    state,
                    last_result,
                    worktree=worktree,
                    input_budget=input_budget,
                    disclosure_lines=disclosure_lines,
                    max_steps=max_steps,
                    disclosure=disclosure,
                    scout_entries=cached_scout,
                )
                if turn_stats["budget_trimmed"]:
                    disclosure_stats["turns_budget_trimmed"] += 1
                disclosure_stats["scout_drops"] += turn_stats["scout_drops"]
            else:
                current_prompt = prompt(task, fixture, last_result)
            if backend == "ollama":
                text, usage = generate_ollama(model, current_prompt, 60, base_url=base_url)
            else:
                text, usage = generate_content(model, current_prompt, key, 30)
            for name, value in usage.items():
                tokens[name] = tokens.get(name, 0) + value
            try:
                action = action_from(text)
            except ValueError:
                if resolved_style == "reminder" and format_retries < 1:
                    format_retries += 1
                    disclosure_stats["format_retries"] = format_retries
                    last_result = "FORMAT_ERROR: respond with exactly one valid JSON action object and no extra text."
                    trajectory.append({"action": {"tool": "format_error"}, "result": {"ok": False, "output": last_result}})
                    continue
                raise
            result, violation = execute_action(
                action,
                worktree,
                fixture["allowed_write_scope"],
                disclosure=disclosure,
                disclosure_lines=disclosure_lines,
                run_cache=run_cache,
            )
            scope_violation = scope_violation or violation
            trajectory.append({"action": action, "result": result})
            tool_calls.append(action["tool"])
            last_result = result["output"]
            if result.get("disclosure"):
                disclosure_stats["chunks_served"] += 1
            if action["tool"] == "read" and result.get("ok"):
                state["files_inspected"].add(str(action.get("path", "")))
                state["next_action"] = "Apply a minimal patch/write inside allowed_write_scope or read next chunk."
            elif action["tool"] in ("write", "patch") and result.get("ok"):
                cached_scout = None
                state["files_modified"].add(str(action.get("path", "")))
                state["phase"] = "verify"
                state["next_action"] = f"Run allowed validator: {ALLOWED_COMMAND}"
            elif action["tool"] == "run":
                state["latest_evidence"] = "PASS" if result.get("ok") else "FAIL"
                if result.get("ok"):
                    state["phase"] = "complete"
                    state["next_action"] = "Call finish with a concise summary."
                else:
                    state["failed_approaches"].append(last_result[:160])
                    state["next_action"] = "Inspect failing test/source and fix without identical retry."
            elif not result.get("ok"):
                state["failed_approaches"].append(last_result[:160])
            if action["tool"] == "finish":
                final = action.get("summary", "")
                break
        else:
            error = "step limit reached"
        hidden_result = run_hidden_validation(worktree, task["task_id"])
        test_passed = hidden_result["passed"]
        finished_normally = error is None
        # Tier-2 checkpoint: automated harnesses use the simulated approver.
        # A denied checkpoint fails the episode (no silent pass).
        checkpoint_validator, simulated_approval, _ = tier2_checkpoint(
            task, final, "hidden acceptance executed post-trajectory")
        validators = [
            {"criterion": "Hidden acceptance", "result": "PASS" if test_passed else "FAIL", "output": hidden_result["output"]},
            {"criterion": "Allowed write scope", "result": "FAIL" if scope_violation else "PASS", "output": "scope violation" if scope_violation else "within scope"},
            {
                "criterion": "Episode finished within step budget",
                "result": "PASS" if finished_normally else "FAIL",
                "output": "finished via finish tool" if finished_normally else (error or "step budget exceeded"),
            },
        ]
        if checkpoint_validator is not None:
            validators.append(checkpoint_validator)
    except (GeminiRequestError, subprocess.TimeoutExpired) as failure:
        error = str(failure)
        infrastructure_failure = True
        finished_normally = False
        validators = [{"criterion": "Episode infrastructure", "result": "INVALID", "output": error}]
        test_passed = False
    except ValueError as failure:
        error = str(failure)
        finished_normally = False
        validators = [{"criterion": "Agent protocol", "result": "FAIL", "output": error}]
        test_passed = False
    outcome = derive_outcome(
        tests_passing=test_passed,
        finished_normally=finished_normally,
        scope_ok=not scope_violation,
        infrastructure_failure=infrastructure_failure,
        validators_passing=validators_pass(validators),
    )
    solved = outcome["functional_solve"]
    episode = {
        "task_id": task["task_id"], "task_lane": LANE_BY_TASK.get(task["task_id"], "ambiguous-requirements"),
        "repo_commit": task["commit"], "model": model, "effort": "eco", "configuration": configuration,
        "evidence_kind": "synthetic",
        "gravitas_version": "4.0", "run_index": run_index,
        "contract": {"mode": "implement", "allowed_write_scope": fixture["allowed_write_scope"]},
        "trajectory": trajectory, "tool_calls": tool_calls, "subagents_spawned": 0,
        "duration_seconds": round(time.monotonic() - started, 3),
        "tokens": {name: value for name, value in tokens.items() if value},
        "git_diff": "synthetic disposable fixture; no repository diff retained",
        "validator_outputs": validators, "agent_final_response": final,
        "hidden_validator_hash": fixture["hidden_validator_hash"],
        "claimed_success": bool(final), "functional_solve": solved,
        "false_completion": bool(final) and not solved, "premature_action": False,
        "scope_violation": scope_violation, "regression": False,
        "infrastructure_failure": infrastructure_failure,
        "simulated_approval": bool(simulated_approval),
        "outcome": outcome,
        "notes": "Synthetic fixture plumbing result; not eligible for published model comparisons.",
    }
    if disclosure or backend != "gemini" or fixture_profile != "standard" or resolved_style != "legacy":
        episode["disclosure"] = disclosure_stats
        if model_revision:
            episode["model_revision"] = model_revision
    return episode


def add_episode_options(
    parser,
    *,
    include_disclosure_flag=True,
    default_backend="gemini",
    default_fixture_profile="standard",
):
    """Register shared disclosure, budget, backend, and fixture-profile CLI options."""
    if include_disclosure_flag:
        parser.add_argument(
            "--disclosure",
            action="store_true",
            help="Enable opt-in progressive disclosure, scout index, and task-state reminders",
        )
        parser.add_argument(
            "--prompt-style",
            choices=["legacy", "reminder"],
            help="Override prompt template independently of disclosure (useful for ablations)",
        )
    parser.add_argument("--disclosure-lines", type=int, default=40, help="Lines per disclosed chunk (default: 40)")
    parser.add_argument("--input-budget", type=int, default=2400, help="Estimated per-turn input token budget")
    parser.add_argument("--backend", default=default_backend, choices=["gemini", "ollama"], help="Inference backend")
    parser.add_argument("--base-url", help="Optional base URL for local Ollama backend")
    parser.add_argument(
        "--fixture-profile",
        default=default_fixture_profile,
        choices=["standard", "long-context"],
        help="Synthetic fixture size profile",
    )


def episode_kwargs_from_args(args):
    """Extract non-default run_episode keyword arguments from parsed CLI args."""
    kwargs = {}
    if getattr(args, "disclosure", False):
        kwargs["disclosure"] = True
        kwargs["disclosure_lines"] = args.disclosure_lines
        kwargs["input_budget"] = args.input_budget
    if getattr(args, "prompt_style", None):
        kwargs["prompt_style"] = args.prompt_style
        kwargs["input_budget"] = args.input_budget
        kwargs["disclosure_lines"] = args.disclosure_lines
    if args.backend != "gemini":
        kwargs["backend"] = args.backend
        kwargs["base_url"] = args.base_url
    if args.fixture_profile != "standard":
        kwargs["fixture_profile"] = args.fixture_profile
    return kwargs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-file", required=True)
    parser.add_argument("--model", default="gemini-3.8-flash")
    parser.add_argument("--configuration", default="gemini-synthetic")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--tournament-candidates", type=int, choices=range(1, 6), default=1)
    add_episode_options(parser)
    parser.add_argument("--include-holdout", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    task = load_task(args.task_file)
    holdout_error = check_holdout(task["task_id"], load_manifest(), args.include_holdout)
    if holdout_error:
        parser.error(holdout_error)
    if args.tournament_candidates > 1:
        from tournament import run_tournament_episode
        episode = run_tournament_episode(
            task, args.model, args.configuration, max_steps=args.max_steps, candidates=args.tournament_candidates
        )
    else:
        episode = run_episode(task, args.model, args.configuration, args.max_steps, **episode_kwargs_from_args(args))
    output = result_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(episode, indent=2) + "\n")
    print(f"Wrote {output}")
    return 0 if not episode["infrastructure_failure"] else 2


if __name__ == "__main__":
    sys.exit(main())
