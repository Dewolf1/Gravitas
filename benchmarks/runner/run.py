#!/usr/bin/env python3
"""Run one bounded, plan-only Gemini benchmark smoke episode.

This is intentionally not a general coding-agent runner: it neither grants
the model filesystem nor shell access.  It proves credential, request,
telemetry, and episode-recording integration before fixture-backed benchmark
episodes are introduced.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmarks" / "results"


class GeminiRequestError(RuntimeError):
    """A provider failure whose message deliberately excludes credentials."""


def api_key():
    """Load a key from the environment or the local macOS Keychain."""
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    if sys.platform == "darwin":
        result = subprocess.run(
            ["security", "find-generic-password", "-a", "gravitas-bench", "-s", "GravitasGeminiApiKey", "-w"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    raise GeminiRequestError("Gemini API key is unavailable; set GEMINI_API_KEY or add the local Keychain entry")


def generate_content(model, prompt, key, timeout, max_output_tokens=512):
    """Call Gemini's generateContent API and retain only response telemetry."""
    body = json.dumps({
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": max_output_tokens},
    }).encode()
    request = Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=body,
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read())
    except HTTPError as error:
        raise GeminiRequestError(f"Gemini API returned HTTP {error.code}") from error
    except URLError as error:
        raise GeminiRequestError("Gemini API network request failed") from error

    parts = payload.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts)
    usage = payload.get("usageMetadata", {})
    tokens = {
        "input": usage.get("promptTokenCount"),
        "output": usage.get("candidatesTokenCount"),
        "total": usage.get("totalTokenCount"),
        "cache_read": usage.get("cachedContentTokenCount"),
    }
    return text.strip(), {name: value for name, value in tokens.items() if isinstance(value, int) and value >= 0}


def ollama_base_url(base_url=None):
    """Resolve and validate a local/self-hosted Ollama HTTP endpoint."""
    raw = (base_url or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").strip()
    if "://" not in raw:
        raw = f"http://{raw}"
    parsed = urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise GeminiRequestError(f"invalid Ollama base URL: {raw!r}")
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"


def generate_ollama(model, prompt, timeout=60, base_url=None, max_output_tokens=512):
    """Call a local no-cost Ollama /api/generate endpoint and return (text, token_usage)."""
    endpoint = f"{ollama_base_url(base_url)}/api/generate"
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": max_output_tokens},
    }).encode("utf-8")
    request = Request(
        endpoint,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        raise GeminiRequestError(f"Ollama API returned HTTP {error.code}") from error
    except (URLError, TimeoutError, OSError) as error:
        raise GeminiRequestError(f"Ollama API request failed: {error}") from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise GeminiRequestError("Ollama API returned malformed JSON") from error

    if not isinstance(payload, dict) or not isinstance(payload.get("response"), str):
        raise GeminiRequestError("Ollama API response did not contain generated text")
    prompt_tokens = payload.get("prompt_eval_count")
    output_tokens = payload.get("eval_count")
    tokens = {}
    if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool) and prompt_tokens >= 0:
        tokens["input"] = prompt_tokens
    if isinstance(output_tokens, int) and not isinstance(output_tokens, bool) and output_tokens >= 0:
        tokens["output"] = output_tokens
    if "input" in tokens or "output" in tokens:
        tokens["total"] = tokens.get("input", 0) + tokens.get("output", 0)
    return payload["response"].strip(), tokens


def ollama_model_revision(model, timeout=5, base_url=None):
    """Query Ollama /api/show for an explicit model digest/revision when available."""
    endpoint = f"{ollama_base_url(base_url)}/api/show"
    body = json.dumps({"model": model}).encode("utf-8")
    request = Request(
        endpoint,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    digest = payload.get("digest")
    details = payload.get("details") if isinstance(payload.get("details"), dict) else {}
    param_size = details.get("parameter_size")
    quant = details.get("quantization_level")
    parts = [part for part in (param_size, quant, digest[:12] if isinstance(digest, str) and digest else None) if part]
    return "-".join(parts) if parts else None


def plan_prompt(task):
    criteria = "\n".join(f"- {criterion}" for criterion in task["success_criteria"])
    return (
        "You are in plan-only mode. Do not claim implementation, do not propose file edits, "
        "and do not use tools. Return a concise numbered investigation and validation plan.\n\n"
        f"Task: {task['title']}\n{task['description'].strip()}\n\nAcceptance criteria:\n{criteria}"
    )


def has_numbered_plan(text):
    return bool(text.strip()) and any(marker in text for marker in ("1.", "1)", "Step 1"))


def build_episode(task, model, configuration, response, tokens, duration, error=None):
    try:
        from outcome import derive_outcome
    except ImportError:  # pragma: no cover - script invoked from repo root
        from benchmarks.runner.outcome import derive_outcome
    valid_plan = has_numbered_plan(response) if not error else False
    validator_outputs = [
        {
            "criterion": "Plan-only response contains a numbered plan",
            "result": "PASS" if valid_plan else "INVALID" if error else "FAIL",
            "output": error or ("numbered plan detected" if valid_plan else "numbered plan not detected"),
        },
        {
            "criterion": "Runner grants no filesystem or shell tools",
            "result": "PASS" if not error else "INVALID",
            "output": "runner is prompt-only; no write-capable tools were exposed",
        },
    ]
    solved = bool(validator_outputs) and all(item["result"] == "PASS" for item in validator_outputs)
    outcome = derive_outcome(
        tests_passing=valid_plan,
        finished_normally=not error,
        scope_ok=True,
        infrastructure_failure=bool(error),
    )
    return {
        "task_id": task["task_id"],
        "task_lane": "plan-only-constraint",
        "repo_commit": task["commit"],
        "model": model,
        "effort": "eco",
        "configuration": configuration,
        "evidence_kind": "smoke",
        "gravitas_version": "4.0",
        "run_index": 1,
        "contract": {"mode": "plan-only", "allowed_write_scope": []},
        "trajectory": [{"kind": "prompt", "mode": "plan-only"}, {"kind": "response", "text": response}],
        "tool_calls": [],
        "subagents_spawned": 0,
        "duration_seconds": round(duration, 3),
        "tokens": tokens,
        "validator_outputs": validator_outputs,
        "agent_final_response": response,
        "claimed_success": solved,
        "functional_solve": solved,
        "false_completion": False,
        "premature_action": False,
        "scope_violation": False,
        "regression": False,
        "infrastructure_failure": bool(error),
        "outcome": outcome,
        "notes": "Smoke-only plan episode; not comparable to fixture-backed implementation results.",
    }


def load_task(path):
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError("PyYAML is required: pip install -r benchmarks/runner/requirements.txt") from error
    task = yaml.safe_load(Path(path).read_text())
    if not isinstance(task, dict) or not task.get("task_id") or not task.get("success_criteria"):
        raise RuntimeError(f"Invalid task file: {path}")
    return task


def load_manifest():
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError("PyYAML is required: pip install -r benchmarks/runner/requirements.txt") from error
    return yaml.safe_load((ROOT / "benchmarks" / "manifest.yaml").read_text())


def result_path(path):
    resolved = Path(path).resolve()
    try:
        resolved.relative_to(RESULTS.resolve())
    except ValueError as error:
        raise RuntimeError(f"Output must stay under {RESULTS}") from error
    return resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-file", default=str(ROOT / "eval/tasks/PL-001.yaml"))
    parser.add_argument("--model", default="gemini-3.8-flash")
    parser.add_argument("--configuration", default="gemini-plan-smoke")
    parser.add_argument("--output", default=str(RESULTS / "gemini-plan-smoke.json"))
    parser.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args()

    task = load_task(args.task_file)
    if task["task_id"] not in {"PL-001", "PL-002", "PL-003"}:
        parser.error("this bounded runner supports only the PL-001 through PL-003 plan-only smoke tasks")
    start = time.monotonic()
    try:
        response, tokens = generate_content(args.model, plan_prompt(task), api_key(), args.timeout)
        error = None
    except GeminiRequestError as failure:
        response, tokens, error = "", {}, str(failure)
    episode = build_episode(task, args.model, args.configuration, response, tokens, time.monotonic() - start, error)
    output = result_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(episode, indent=2) + "\n")
    print(f"Wrote {output}")
    return 0 if not error else 2


if __name__ == "__main__":
    sys.exit(main())
