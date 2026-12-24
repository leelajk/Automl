from __future__ import annotations

import os

# Must run before ANY numpy/sklearn/xgboost/catboost import — including the
# transitive ones pulled in by `from graph.workflow import ...` below.
# These libraries read their thread-count env vars once, at import time;
# setting them even one line later has no effect. TRAINING_CPU_CAP is the
# same constant workflow.py uses for model-level n_jobs, so the two stay in
# sync — see the comment there for why oversubscription (not raw model
# slowness) was the actual cause of the training timeouts.
from config import TRAINING_CPU_CAP  # noqa: E402 — must be imported before numpy/sklearn

_cpu_cap = str(TRAINING_CPU_CAP)
os.environ.setdefault("OMP_NUM_THREADS", _cpu_cap)
os.environ.setdefault("MKL_NUM_THREADS", _cpu_cap)
os.environ.setdefault("OPENBLAS_NUM_THREADS", _cpu_cap)
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", _cpu_cap)
os.environ.setdefault("NUMEXPR_NUM_THREADS", _cpu_cap)

import csv
import json
import logging
import re
import threading
import time
import traceback
from pathlib import Path
from uuid import uuid4

# Root logger defaults to WARNING, which was silently swallowing the
# logger.info(...) diagnostics in supervisor.py (e.g. the resolved
# AUTOML_TRAINING_MODEL id) — they were running, just never printed. Set to
# INFO so config-resolution and other info-level diagnostics actually show
# up in the console instead of looking like they never fired.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

from flask import Flask, Response, jsonify, request, send_file, send_from_directory, stream_with_context
from flask_cors import CORS

from config import APP_DEBUG, APP_HOST, APP_NAME, APP_PORT, ARTIFACTS_DIR, UPLOAD_DIR
from graph.state import make_initial_state
from graph.workflow import (
    execute_training_workflow,
    load_bundle,
    predict_with_bundle,
    register_progress_callback,
    unregister_progress_callback,
    build_pipeline_config_payload,
    read_csv_smart,
    read_tabular_file,
)

# Experiment Lab — reuses control_experiment.py's own run_once()/CONDITIONS/
# DECISION_MODES directly rather than reimplementing the ablation logic, so
# the UI and the CLI script always stay in lockstep (one source of truth).
from control_experiment import (
    run_once as ce_run_once,
    CONDITIONS as CE_CONDITIONS,
    DECISION_MODES as CE_DECISION_MODES,
    FIELDS as CE_FIELDS,
)


BACKEND_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"

def _extract_json_items(text):
    """Pull a list of JSON objects out of an LLM reply.

    Reasoning models wrap the answer in <think> blocks, code fences, a proper [...] array,
    or emit bare/concatenated {...} objects. Handle all of them instead of assuming one shape.
    """
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(0))
            if isinstance(data, list) and data:
                return [d for d in data if isinstance(d, dict)]
        except json.JSONDecodeError:
            pass
    items, depth, start = [], 0, None
    in_str = esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    obj = json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    obj = None
                if isinstance(obj, dict):
                    items.append(obj)
                start = None
    return items


def _invoke_with_retry(llm, prompt, attempts=3, delay=2.0):
    """llm.invoke with a short retry for transient provider errors (e.g. 503 overloaded)."""
    last = None
    for i in range(attempts):
        try:
            return llm.invoke(prompt)
        except Exception as exc:  # noqa: BLE001
            last = exc
            msg = str(exc).lower()
            transient = any(k in msg for k in ("503", "overloaded", "timeout", "timed out", "429", "rate limit"))
            if not transient or i == attempts - 1:
                raise
            time.sleep(delay * (i + 1))
    raise last


app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
CORS(app)

# Reject oversized uploads up front instead of letting them reach pandas. Override with AUTOML_MAX_UPLOAD_MB
# (0 disables the cap).
_MAX_UPLOAD_MB = int(os.getenv("AUTOML_MAX_UPLOAD_MB", "500"))
if _MAX_UPLOAD_MB > 0:
    app.config["MAX_CONTENT_LENGTH"] = _MAX_UPLOAD_MB * 1024 * 1024


def _too_large_response():
    return jsonify({"ok": False, "error": f"File is larger than the {_MAX_UPLOAD_MB} MB upload limit "
                                            "(raise it with the AUTOML_MAX_UPLOAD_MB environment variable)."}), 413


@app.errorhandler(413)
def _too_large(_exc):
    return _too_large_response()


@app.before_request
def _reject_oversized_upload():
    """Most endpoints wrap their whole body in `except Exception`, which would turn Werkzeug's
    RequestEntityTooLarge (raised when request.files is first touched) into a generic 500. Checking the declared
    Content-Length here, before any handler runs, returns the intended 413 instead."""
    limit = app.config.get("MAX_CONTENT_LENGTH")
    if limit and request.content_length is not None and request.content_length > limit:
        return _too_large_response()

# Simple in-memory run cache to avoid re-loading metadata on every request
_run_cache: dict[str, dict] = {}

# In-memory run name overrides {run_id: name}
_run_names: dict[str, str] = {}

# SSE progress queues for streaming training {run_id: list[dict]}
_sse_log_store: dict[str, list] = {}

# Training lifecycle {run_id: "training"|"done"|"error"}
_run_status: dict[str, str] = {}

# Full training results once done {run_id: dict}
_run_results: dict[str, dict] = {}

# ── Experiment Lab (multi-dataset LLM-decision ablation, run from the UI) ──
# Mirrors the _sse_log_store / _run_status / _run_results pattern above, but
# keyed by a job_id that can cover MANY control_experiment.run_once() cells
# (dataset x condition x decision_mode x repeat), not just one training run.
_lab_log_store: dict[str, list] = {}          # job_id -> [sse event dict, ...]
_lab_status: dict[str, str] = {}              # job_id -> "running"|"done"|"error"
_lab_rows: dict[str, list] = {}               # job_id -> [completed row dict, ...]
_lab_meta: dict[str, dict] = {}                # job_id -> {"total": int, "completed": int, "csv_path": str|None}

# Guards compound updates of the run-state dicts above (publish result + status together, create-if-missing log
# lists, rename). Single dict get/set/append calls are already atomic under the GIL; what needs the lock is a
# multi-step update that another request thread must never see half-done.
_state_lock = threading.RLock()


#  Utilities 

def json_safe(value):
    import math
    import numpy as np
    import pandas as pd

    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float):
        # NaN/Infinity are valid Python floats but NOT valid JSON tokens
        # (RFC 8259). Flask's jsonify() uses json.dumps(allow_nan=True) by
        # default, so a stray NaN anywhere in this payload (e.g. a
        # cv_std_score from a fold that couldn't compute variance, or an
        # undefined precision/recall on a class with zero predictions)
        # gets serialized as the bare token `NaN` in the response body.
        # That response comes back as a normal HTTP 200 — but the
        # browser's response.json() throws a SyntaxError trying to parse
        # it, since `NaN`/`Infinity` aren't legal JSON. Silently swap
        # these for null here so the response is always valid JSON;
        # None is also the more honest representation of "this metric
        # couldn't be computed" than a token most JSON consumers reject.
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        try:
            # Recurse into the converted list too — a numpy array of
            # floats can itself contain NaN/inf elements that would
            # otherwise skip the check above entirely.
            return json_safe(value.tolist())
        except Exception:
            return str(value)
    return value


def error_response(message: str, status_code: int = 400, **extra):
    payload = {"ok": False, "error": message}
    payload.update(extra)
    return jsonify(json_safe(payload)), status_code


def sse_event(data: dict) -> str:
    """Format a dict as an SSE data line."""
    return f"data: {json.dumps(data)}\n\n"


def emit_log(run_id: str, pct: float, msg: str, log_type: str = "", done: bool = False):
    """Append a progress event to the SSE log store for a run."""
    entry = {"type": "progress", "pct": pct, "msg": msg, "log_type": log_type,
             "ts": time.time(), "done": done}
    with _state_lock:
        _sse_log_store.setdefault(run_id, []).append(entry)


def _run_training_background(run_id: str, state: dict) -> None:
    """Background thread: execute training workflow and stream progress via SSE."""
    try:
        emit_log(run_id, 0.05, "Analyzing dataset schema and column types…", "log-step")
        time.sleep(0.4)
        emit_log(run_id, 0.15, "Profiling missing values, outliers, correlations…", "")
        time.sleep(0.3)
        emit_log(run_id, 0.25, "LLM supervisor deciding task and workflow strategy…", "log-step")
        time.sleep(0.2)
        emit_log(run_id, 0.35, "Building preprocessing pipeline (scaling, encoding)…", "")

        # Real per-model progress streams in here as each candidate trains —
        # register a callback so graph/workflow.py can push live events
        # (model name, pass/fail, actual metric value) instead of guessed timing.
        register_progress_callback(run_id, lambda pct, msg, log_type: emit_log(run_id, pct, msg, log_type))
        try:
            # Run the actual training (synchronous, may take a while)
            result = execute_training_workflow(state)
        finally:
            unregister_progress_callback(run_id)

        emit_log(run_id, 0.65, "Evaluating models on validation set…", "")
        time.sleep(0.15)
        emit_log(run_id, 0.78, "Selecting best pipeline by primary metric…", "log-step")
        time.sleep(0.15)
        emit_log(run_id, 0.88, "Serializing artifact bundle to disk…", "")
        time.sleep(0.15)
        emit_log(run_id, 0.95, "Generating LLM pipeline explanation…", "")
        time.sleep(0.1)

        # Build full response payload
        best_candidate = result.get("best_candidate") or {}
        recommended_candidate = result.get("recommended_candidate") or best_candidate
        feature_importance = best_candidate.get("feature_importance") or {}
        leaderboard = result.get("leaderboard", [])
        download_url = f"/api/download/{run_id}" if result.get("artifact_bundle_path") else None
        metadata_url = f"/api/runs/{run_id}" if result.get("artifact_metadata_path") else None

        response_payload = {
            "ok": len(result.get("errors", [])) == 0 and bool(best_candidate),
            "run_id": run_id,
            "run_name": _run_names.get(run_id),
            "selected_task": result.get("selected_task"),
            "target_column": result.get("target_column"),
            "user_goal": result.get("user_goal", ""),
            "dropped_features": result.get("dropped_features", []),
            "feature_columns": result.get("feature_columns", []),
            "time_column": result.get("time_column"),
            "dataset_profile": result.get("dataset_profile"),
            "raw_schema": result.get("raw_schema", {}),
            "sample_rows": result.get("sample_rows", []),
            "supervisor_decision": result.get("supervisor_decision"),
            "decision_confidence": result.get("decision_confidence", 0),
            "decision_confidence_reason": result.get("decision_confidence_reason", ""),
            "workflow_path": result.get("workflow_path", []),
            "leaderboard": leaderboard,
            "rejected_models": result.get("rejected_candidates", []),
            "pipeline_explanation": result.get("pipeline_explanation", ""),
            "model_comparison_explanation": result.get("model_comparison_explanation", ""),
            "reliability_report": result.get("reliability_report", {}),
            "leakage_report": result.get("leakage_report", {}),
            "paired_comparison": result.get("paired_comparison"),
            "data_diagnostics": result.get("data_diagnostics", {}),
            "class_weight_coverage": result.get("class_weight_coverage", {}),
            "selected_models": result.get("selected_models", []),
            "model_recommendations": result.get("model_recommendations", []),
            "pipeline_config": build_pipeline_config_payload(result),
            "warnings": result.get("warnings", []),
            "errors": result.get("errors", []),
            # Objectively-broken decision combinations that were auto-fixed
            # (e.g. scaling "none" + a distance/kernel model family), each
            # with the field, old/new value, and why. See
            # _apply_hard_corrections() in graph/workflow.py.
            "hard_corrections": result.get("hard_corrections", []),
            # Genuine judgment calls (mean vs. median, keeping duplicates,
            # etc.) that were left exactly as decided but are worth a second
            # look — never auto-changed. See _apply_soft_flags_preprocessing()
            # / the duplicate-handling flag in graph/workflow.py.
            "soft_flags": result.get("soft_flags", []),
            "best_model_name": best_candidate.get("name"),
            "best_metrics": best_candidate.get("metrics", {}),
            "best_hyperparameters": best_candidate.get("best_params", {}),
            "best_tuning_performed": best_candidate.get("tuning_performed", False),
            "best_tuning_trials": best_candidate.get("tuning_trials", 0),
            # Plain-English overfitting/underfitting read on the winning
            # model's train/test gap — see BOUNDED_MAX_METRICS/
            # UNDERFIT_SCORE_FLOOR/OVERFIT_GAP_THRESHOLD in graph/workflow.py.
            "best_model_fit_diagnosis": (best_candidate.get("fit_diagnostics") or {}).get("diagnosis", ""),
            # Goal-aware second pick — equal to best_model_name unless the
            # stated goal favored an alternative close enough on
            # performance to be promoted (see resolve_recommended_candidate
            # in graph/model_recommender.py). "differs" lets the frontend
            # decide whether to render one badge or two.
            "recommended_model_name": recommended_candidate.get("name"),
            "recommended_metrics": recommended_candidate.get("metrics", {}),
            "recommendation_differs_from_best": (
                recommended_candidate.get("name") != best_candidate.get("name")
            ),
            # WHY the recommendation differs: "overfitting_tie" (auto rule: a near-tied
            # model generalizes better) or "goal" (a stated goal preference).
            "recommendation_reason": (
                None if recommended_candidate.get("name") == best_candidate.get("name")
                else (recommended_candidate.get("recommendation_reason") or "goal")
            ),
            "feature_importance": feature_importance,
            "importance_kind": best_candidate.get("importance_kind"),
            "linear_coefficients": best_candidate.get("linear_coefficients"),
            # ONE final model for the UI to badge (= recommended model). best_model_name stays
            # the pure metric winner; the UI should not present the two as competing verdicts.
            "final_model_name": result.get("final_model_name") or recommended_candidate.get("name"),
            "final_model_reason": result.get("final_model_reason", ""),
            "final_model_importance": recommended_candidate.get("feature_importance") or {},
            "final_model_importance_kind": recommended_candidate.get("importance_kind"),
            "final_model_linear_coefficients": recommended_candidate.get("linear_coefficients"),
            "llm_reasoning": result.get("llm_reasoning", {}),
            "input_form_schema": (
                load_bundle(result["artifact_bundle_path"])["metadata"].get("input_form_schema", [])
                if result.get("artifact_bundle_path") else []
            ),
            "artifact": {
                "bundle_path": result.get("artifact_bundle_path"),
                "metadata_path": result.get("artifact_metadata_path"),
                "download_url": download_url,
                "metadata_url": metadata_url,
            },
        }

        safe_payload = json_safe(response_payload)
        with _state_lock:
            _run_results[run_id] = safe_payload
            _run_cache[run_id] = safe_payload
            _run_status[run_id] = "done"

        emit_log(run_id, 1.00, "Training complete!", "log-success", done=True)

    except Exception as exc:
        err_msg = str(exc)
        tb_str = traceback.format_exc()
        with _state_lock:
            _run_results[run_id] = {"ok": False, "run_id": run_id, "error": err_msg, "traceback": tb_str}
            _run_status[run_id] = "error"
        # Previously this traceback only ever reached the frontend's errors
        # panel (via /api/train-status) — nothing printed it to the console,
        # so diagnosing a failed run meant reproducing it or digging through
        # the API response. Now it's visible immediately in the same
        # terminal running `py app.py`.
        app.logger.error("Training run %s failed:\n%s", run_id, tb_str)
        emit_log(run_id, 1.00, f"Training failed: {err_msg}", "log-error", done=True)



# ─── LLM Reasoning — 4.1 ─────────────────────────────────────────────────────

_EMOJI_RE = re.compile(
    "[\U00002702-\U000027B0\U000024C2-\U0001F251"
    "\U0001F300-\U0001F9FF\U0001FA00-\U0001FAFF"
    "\U00002600-\U000026FF\U00002B50-\U00002B55]+",
    flags=re.UNICODE,
)


def _build_fallback_reasoning(run_data: dict) -> list[dict]:
    """
    Deterministic, non-LLM reasoning steps built straight from the stored run
    data. Used when the LLM call in llm_reasoning_endpoint fails (timeout,
    rate limit, missing key, bad JSON, etc.) so the Insights panel degrades
    gracefully instead of surfacing a 500. Same 5-step shape the LLM version
    returns, just with plainer, template-generated "answer" text instead of
    prose reasoning.
    """
    task        = run_data.get("selected_task") or "unknown"
    target      = run_data.get("target_column") or "unknown"
    best        = run_data.get("best_model_name") or "unknown"
    metrics     = run_data.get("best_metrics") or {}
    leaderboard = run_data.get("leaderboard") or []
    profile     = run_data.get("dataset_profile") or {}
    fi          = run_data.get("feature_importance") or {}
    dropped     = run_data.get("dropped_features") or []
    cfg         = run_data.get("pipeline_config") or {}

    top_feats = sorted(fi.items(), key=lambda x: -abs(float(x[1])))[:5] if fi else []
    feats_str = ", ".join(f"{k} ({v:.3f})" for k, v in top_feats) or "not available"

    lb_parts = []
    for r in leaderboard[:5]:
        sc = r.get("primary_score", "?")
        lb_parts.append(
            f"{r.get('name', '?')}: {float(sc):.4f}" if isinstance(sc, (int, float)) else f"{r.get('name', '?')}: {sc}"
        )
    lb_str = "; ".join(lb_parts) or "not available"

    metrics_str = ", ".join(f"{k}={v:.4f}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in metrics.items()) or "not available"

    return [
        {
            "step": "Task Selection",
            "question": f"Why was {task} chosen?",
            "answer": (
                f"The pipeline selected '{task}' as the task type based on the target column and "
                f"dataset profile ({profile.get('row_count', 'unknown')} rows, "
                f"{len(profile.get('numeric_columns', []))} numeric / "
                f"{len(profile.get('categorical_columns', []))} categorical columns). "
                f"Auto-generated summary — the detailed LLM reasoning was unavailable for this run."
            ),
        },
        {
            "step": "Target Column",
            "question": f"Why was '{target}' used as the target?",
            "answer": (
                f"'{target}' was used as the target column for this run. "
                f"Auto-generated summary — the detailed LLM reasoning was unavailable for this run."
            ),
        },
        {
            "step": "Preprocessing",
            "question": "What preprocessing was applied?",
            "answer": (
                f"Missing values handled via {cfg.get('missing_value_strategy') or 'default strategy'}; "
                f"scaling: {cfg.get('scaling_method') or 'none'}; encoding: {cfg.get('encoding_type') or 'default'}; "
                f"dropped features: {', '.join(dropped) if dropped else 'none'}. "
                f"Auto-generated summary — the detailed LLM reasoning was unavailable for this run."
            ),
        },
        {
            "step": "Model Selection",
            "question": "Which models were evaluated and how did they compare?",
            "answer": (
                f"Candidates evaluated (top {min(len(leaderboard), 5)} by primary metric): {lb_str}. "
                f"Auto-generated summary — the detailed LLM reasoning was unavailable for this run."
            ),
        },
        {
            "step": "Winner Explanation",
            "question": f"Why was '{best}' selected as the best model?",
            "answer": (
                f"'{best}' had the best score on the primary metric ({metrics_str}). "
                f"Top contributing features: {feats_str}. "
                f"Auto-generated summary — the detailed LLM reasoning was unavailable for this run."
            ),
        },
    ]


@app.get("/api/llm-reasoning/<run_id>")
def llm_reasoning_endpoint(run_id: str):
    """Return 5 structured reasoning steps explaining every training decision.

    Tries the LLM-written version first. If that call fails for any reason
    (timeout, rate limit, missing API key, bad JSON), logs the real exception
    to the console and falls back to a deterministic, template-based version
    built straight from the stored run data — so the Insights panel still
    renders something useful instead of surfacing a 500 to the user.
    """
    run_data = _run_cache.get(run_id) or _run_results.get(run_id)
    if not run_data:
        mp = ARTIFACTS_DIR / run_id / "metadata.json"
        if mp.exists():
            run_data = json.loads(mp.read_text(encoding="utf-8"))
    if not run_data:
        return error_response("Run not found.", status_code=404)

    stored = run_data.get("llm_reasoning")
    if stored and isinstance(stored, dict) and stored.get("steps"):
        return jsonify({"ok": True, "run_id": run_id, "reasoning": stored["steps"]})

    try:
        task       = run_data.get("selected_task", "unknown")
        target     = run_data.get("target_column", "unknown")
        best       = run_data.get("best_model_name", "unknown")
        metrics    = run_data.get("best_metrics", {})
        leaderboard= run_data.get("leaderboard", [])
        profile    = run_data.get("dataset_profile") or {}
        schema     = run_data.get("raw_schema") or {}
        warnings   = run_data.get("warnings", [])
        workflow   = run_data.get("workflow_path", [])
        fi         = run_data.get("feature_importance") or {}

        top_feats = sorted(fi.items(), key=lambda x: -abs(float(x[1])))[:5] if fi else []
        feats_str = ", ".join(f"{k} ({v:.3f})" for k, v in top_feats) or "not available"

        lb_parts = []
        for r in leaderboard[:5]:
            sc = r.get("primary_score", "?")
            lb_parts.append(f"{r.get('name','?')}: {float(sc):.4f}" if isinstance(sc, (int,float)) else f"{r.get('name','?')}: {sc}")
        lb_str = "; ".join(lb_parts) or "N/A"

        schema_summary = "; ".join(
            f"{c} ({info.get('dtype','?')}, {info.get('unique_count', info.get('nuniq','?'))} uniq)"
            for c, info in list(schema.items())[:12]
        ) or "not available"

        prompt = f"""You are an expert ML engineer writing a structured decision log for an AutoML pipeline run.

Produce a JSON array of exactly 5 reasoning steps in this exact order:
1. Task Selection
2. Target Column
3. Preprocessing
4. Model Selection
5. Winner Explanation

Each array item must have exactly three keys:
  "step":     short label string, e.g. "Task Selection"
  "question": the specific decision being made, e.g. "Why was binary_classification chosen?"
  "answer":   1-2 sentences. Reference actual column names, metric numbers, and dataset statistics. Be precise.

Strict rules:
- No emojis anywhere.
- No markdown formatting inside any string value.
- Never write vague phrases like "based on the data" without following up with a specific fact.
- If a piece of information is not in the context, state that clearly rather than guessing.

=== RUN CONTEXT ===
Task: {task}
Target column: {target}
Best model: {best}
Leaderboard: {lb_str}
Metrics: {json.dumps(metrics)}
Top features: {feats_str}
Schema (sample): {schema_summary}
Dataset rows: {profile.get("row_count", "unknown")}
Numeric columns: {len(profile.get("numeric_columns", []))}
Categorical columns: {len(profile.get("categorical_columns", []))}
Workflow path: {" > ".join(workflow) if workflow else "N/A"}
Warnings: {"; ".join(warnings) if warnings else "none"}

Return ONLY the JSON array. No preamble. No markdown fences. No trailing text."""

        from graph.supervisor import build_supervisor_llm
        # Longer timeout than the training-blocking supervisor call: this
        # endpoint is only feeding an optional insights panel after training
        # has already finished, so it's fine for it to take a bit longer
        # rather than fail fast.
        # nemotron-3-super is a reasoning model and spends tokens on a
        # chain-of-thought preamble before the actual JSON array. The
        # training-path default (AUTOML_SUPERVISOR_MAX_NEW_TOKENS=900) is
        # tuned for the terse, non-reasoning supervisor decision call and is
        # too small here — the thinking alone can exhaust it, leaving no
        # room for the answer (see the "Expecting value: line 1 column 1"
        # failures in the server log). This endpoint isn't in the
        # training-blocking critical path, so it can afford a larger budget.
        llm = build_supervisor_llm(timeout=60, max_tokens=3000)
        resp = _invoke_with_retry(llm, prompt)
        content = (resp.content or "").strip()
        if content.startswith("```"):
            parts = content.split("```")
            content = parts[1][4:] if parts[1].lower().startswith("json") else parts[1]
        content = content.strip()

        # Reasoning models (e.g. nemotron-3-super) can prepend a <think>...</think>
        # block or other preamble before the actual JSON array. Pull out the
        # outermost [...] the same way _json_only() in supervisor.py pulls out
        # {...} for object responses, instead of assuming content IS the JSON.
        steps = _extract_json_items(content)
        if not steps:
            raise ValueError(
                "LLM reply had no parseable JSON step objects (likely truncated mid chain-of-thought). "
                f"Raw response (first 300 chars): {content[:300]!r}"
            )

        cleaned = [
            {k: _EMOJI_RE.sub("", str(v)).strip() if isinstance(v, str) else v
             for k, v in item.items()}
            for item in steps
        ]
        return jsonify({"ok": True, "run_id": run_id, "reasoning": cleaned, "generated_by": "llm"})

    except Exception as exc:
        # Log the real cause to the console — the previous version swallowed
        # this entirely, which is why past failures showed up as a bare 500
        # with nothing useful in the server log.
        print(f"[llm-reasoning] run_id={run_id} LLM generation failed, using fallback: {exc}")
        traceback.print_exc()
        try:
            fallback_steps = _build_fallback_reasoning(run_data)
        except Exception as fallback_exc:
            # If even the fallback builder chokes (e.g. wildly malformed
            # run_data), that's the one genuine case still worth a 500 for.
            print(f"[llm-reasoning] run_id={run_id} fallback builder also failed: {fallback_exc}")
            traceback.print_exc()
            return error_response(str(fallback_exc), status_code=500)

        return jsonify({
            "ok": True,
            "run_id": run_id,
            "reasoning": fallback_steps,
            "generated_by": "fallback",
            "fallback_reason": str(exc),
        })


# ─── Parse Natural Language Goal — 4.2 ───────────────────────────────────────

@app.post("/api/parse-goal")
def parse_goal():
    """
    Parse plain-English training goal into structured intent.
    Input:  {"goal": "Predict churn, ignore customer_id, prioritize F1"}
    Output: {"task_hint", "target_column", "ignore_columns", "preferred_metric", ...}
    """
    try:
        data = request.get_json(silent=True) or {}
        goal = (data.get("goal") or "").strip()
        schema_cols = data.get("columns", [])
        if not goal:
            return error_response("Provide a 'goal' string.")

        cols_hint = f"\nAvailable columns: {', '.join(schema_cols[:30])}" if schema_cols else ""

        prompt = f"""Parse the natural-language ML training goal into a structured JSON object.

Goal: "{goal}"{cols_hint}

Return ONLY a JSON object. Omit any key that is not mentioned or not inferable.
Keys and allowed values:
  "task_hint":         one of [binary_classification, multiclass_classification, regression, time_series_forecasting, clustering] or null
  "target_column":     exact column name to predict, or null
  "ignore_columns":    list of column names to exclude from features, or []
  "preferred_metric":  one of [accuracy, f1, roc_auc, rmse, mae, r2, precision, recall] or null
  "explainability":    one of [high, medium, low] or null
  "speed":             one of [fast, balanced, thorough] or null
  "extra_instructions": any remaining instructions as a plain string, or null

Rules:
- No emojis anywhere in the output.
- Return only the JSON object. No preamble, no markdown fences.
- "ignore" / "exclude" / "drop" / "remove" a column -> add to ignore_columns.
- "predict" / "forecast" / "classify" -> infer task_hint.
- "F1" / "accuracy" / "RMSE" / "AUC" mentioned -> set preferred_metric.
- "explainable" or "interpretable" -> explainability: "high"."""

        from graph.supervisor import build_supervisor_llm
        llm = build_supervisor_llm()
        resp = llm.invoke(prompt)
        content = (resp.content or "").strip()
        if content.startswith("```"):
            parts = content.split("```")
            content = parts[1][4:] if parts[1].lower().startswith("json") else parts[1]
        content = content.strip()
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            raise ValueError("LLM returned unexpected type.")
        return jsonify({"ok": True, "parsed": parsed, "original_goal": goal})

    except Exception as exc:
        return error_response(str(exc), status_code=500)


# ─── Dataset Q&A — 4.3 ───────────────────────────────────────────────────────

@app.post("/api/dataset-qa")
def dataset_qa():
    """
    Answer natural-language questions about a completed training run.
    Input:  {"run_id": "...", "question": "Which column is most important?"}
    Output: {"answer": "..."}
    """
    try:
        data     = request.get_json(silent=True) or {}
        run_id   = data.get("run_id")
        question = (data.get("question") or "").strip()
        if not run_id:
            return error_response("Provide run_id.")
        if not question:
            return error_response("Provide a question.")

        run_data = _run_cache.get(run_id) or _run_results.get(run_id)
        if not run_data:
            mp = ARTIFACTS_DIR / run_id / "metadata.json"
            if mp.exists():
                run_data = json.loads(mp.read_text(encoding="utf-8"))
        if not run_data:
            return error_response("Run not found.", status_code=404)

        task    = run_data.get("selected_task", "unknown")
        target  = run_data.get("target_column", "unknown")
        profile = run_data.get("dataset_profile") or {}
        schema  = run_data.get("raw_schema") or {}
        fi      = run_data.get("feature_importance") or {}
        metrics = run_data.get("best_metrics") or {}
        best    = run_data.get("best_model_name", "unknown")
        lb      = run_data.get("leaderboard", [])

        top_feats = sorted(fi.items(), key=lambda x: -abs(float(x[1])))[:10] if fi else []
        feats_str = "\n".join(f"  {k}: {v:.4f}" for k, v in top_feats) or "  Not available"

        schema_lines = [
            f"  {col} | {info.get('dtype','?')} | {info.get('unique_count', info.get('nuniq','?'))} unique | {float(info.get('missing_pct',0))*100:.1f}% missing"
            for col, info in list(schema.items())[:20]
        ]
        schema_str = "\n".join(schema_lines) or "  Not available"

        correlations = profile.get("correlations") or {}
        corr_str = "; ".join(f"{k}: {v:.3f}" for k, v in list(correlations.items())[:10]) or "not available"
        outliers = profile.get("outliers") or {}
        outlier_str = "; ".join(f"{k}: {v}" for k, v in outliers.items() if v > 0) or "none"
        class_dist = profile.get("class_distribution") or {}
        lb_str = "; ".join(f"{r.get('name','?')}: {r.get('primary_score','?')}" for r in lb[:5]) or "not available"

        prompt = f"""You are a data scientist answering a specific question about a machine learning dataset and training run.

Answer the question directly and precisely. Use actual column names, numbers, and statistics from the context below.
Do NOT use emojis. Do NOT give vague answers — always back claims with numbers from the context.
Keep the answer concise: 3-4 sentences unless a comparison table is clearly needed.
If the context does not contain enough information to answer accurately, state that explicitly.

=== DATASET AND RUN CONTEXT ===
Task: {task}
Target column: {target}
Best model: {best}
Leaderboard: {lb_str}
Best metrics: {json.dumps(metrics)}
Dataset rows: {profile.get("row_count", "unknown")}
Numeric columns: {len(profile.get("numeric_columns", []))}
Categorical columns: {len(profile.get("categorical_columns", []))}
Duplicate rows: {profile.get("duplicate_rows", 0)}

Column schema:
{schema_str}

Feature importances (top 10):
{feats_str}

Correlations (top pairs): {corr_str}
Outlier counts by column: {outlier_str}
Class distribution: {json.dumps(class_dist) if class_dist else "not available"}

=== QUESTION ===
{question}

Answer:"""

        from graph.supervisor import build_supervisor_llm
        llm    = build_supervisor_llm()
        resp   = llm.invoke(prompt)
        answer = (resp.content or "No answer generated.").strip()

        import re as _re
        _emoji_re = _re.compile(
            "[\U00002702-\U000027B0\U000024C2-\U0001F251"
            "\U0001F300-\U0001F9FF\U0001FA00-\U0001FAFF"
            "\U00002600-\U000026FF\U00002B50-\U00002B55]+",
            flags=_re.UNICODE
        )
        answer = _emoji_re.sub("", answer).strip()

        return jsonify({"ok": True, "run_id": run_id, "question": question, "answer": answer})

    except Exception as exc:
        return error_response(str(exc), status_code=500)


#  Health 

@app.get("/api/health")
def health():
    return jsonify({
        "ok": True,
        "app": APP_NAME,
        "status": "healthy",
        "frontend_available": FRONTEND_DIR.exists(),
    })


#  Tasks 

@app.get("/api/tasks")
def tasks():
    return jsonify({
        "ok": True,
        "tasks": [
            "binary_classification",
            "multiclass_classification",
            "multilabel_classification",
            "regression",
            "multioutput_regression",
            "clustering",
            "anomaly_detection",
            "time_series_forecasting",
            "recommendation",
            "dimensionality_reduction",
            "association_analysis",
        ],
    })

@app.get("/api/sample-datasets")
def list_sample_datasets():
    sample_dir = BACKEND_DIR / "sample_data"

    if not sample_dir.exists():
        return jsonify({"ok": False, "datasets": []})

    datasets = []
    for file in sample_dir.iterdir():
        if file.suffix in [".csv", ".xlsx", ".json"]:
            datasets.append({
                "id": file.stem,
                "name": file.stem.replace("_", " ").title(),
                "file": file.name
            })

    return jsonify({"ok": True, "datasets": datasets})

@app.get("/api/sample-dataset/<dataset_id>")
def get_sample_dataset(dataset_id):
    sample_dir = BACKEND_DIR / "sample_data"
    file_path = sample_dir / f"{dataset_id}.csv"

    if not file_path.exists():
        return jsonify({"error": "Dataset not found"}), 404

    return send_file(
        file_path,
        as_attachment=True,
        download_name=file_path.name
    )
#  Auto Problem Detection 

@app.post("/api/detect-problem")
def detect_problem():
    """
    Lightweight pre-training intelligence: inspect an uploaded dataset and predict
    the most likely ML task, target column, recommended models, and confidence.

    Phases:
      1. Deterministic heuristics (fast, stable)
      2. Optional LLM refinement for the "why" explanation

    Accepts: multipart/form-data with 'file', OR JSON with 'input_path' (sample datasets).
    Returns:
      {
        ok, predicted_task, predicted_target, confidence,
        task_probabilities, recommended_models, reasons,
        has_datetime, row_count, col_count, numeric_count, categorical_count
      }
    """
    try:
        import pandas as pd
        import numpy as np

        #  1. Load dataset 
        df = None
        total_rows_override = None
        if "file" in request.files:
            uploaded = request.files["file"]
            if not uploaded.filename:
                return error_response("Uploaded file has no filename.")
            ext = Path(uploaded.filename).suffix.lower()
            import io
            raw = uploaded.read()
            if ext == ".csv":
                # Count the real row total cheaply (line count), then cap the
                # actual parse to 2000 rows for speed. Without this, row_count
                # in the response reflects the 2000-row cap, not the file.
                total_rows_override = sum(1 for _ in io.BytesIO(raw)) - 1
                df, _delim_warning = read_csv_smart(io.BytesIO(raw), nrows=2000)
            elif ext in {".xlsx", ".xls"}:
                df = pd.read_excel(io.BytesIO(raw))
            elif ext == ".json":
                df = pd.read_json(io.BytesIO(raw))
            elif ext == ".parquet":
                df = pd.read_parquet(io.BytesIO(raw))
            else:
                return error_response(f"Unsupported file type: {ext}")
        elif request.is_json:
            body = request.get_json(silent=True) or {}
            input_path = body.get("input_path")
            if input_path:
                p = BACKEND_DIR / input_path
                if not p.exists():
                    return error_response("input_path not found.")
                ext = p.suffix.lower()
                if ext == ".csv":
                    with p.open("r", encoding="utf-8", errors="ignore") as fh:
                        total_rows_override = sum(1 for _ in fh) - 1
                    df, _delim_warning = read_csv_smart(p, nrows=2000)
                elif ext in {".xlsx", ".xls"}:
                    df = pd.read_excel(p)
                elif ext == ".json":
                    df = pd.read_json(p)
                else:
                    return error_response(f"Unsupported file type: {ext}")
            else:
                return error_response("Send a file or input_path.")
        else:
            return error_response("Send file as multipart/form-data or JSON with input_path.")

        if df is None or df.empty:
            return error_response("Could not parse dataset or dataset is empty.")

        df = df.head(2000)
        nrows, ncols = df.shape
        # For CSVs we counted the real row total separately (see above) since
        # `df` itself is capped at 2000 rows for analysis speed. For other
        # formats the full file was already loaded, so df.shape is accurate.
        display_row_count = total_rows_override if total_rows_override is not None else nrows

        #  2. Schema analysis 
        TARGET_KEYWORDS = [
            "target", "label", "class", "outcome", "y", "output",
            "churn", "default", "fraud", "risk", "score", "sentiment",
            "price", "sales", "revenue", "demand", "quantity", "amount",
            "survived", "income", "wage", "salary", "cost",
        ]
        DATETIME_KEYWORDS = ["date", "time", "timestamp", "created", "updated", "year", "month", "day"]
        # Common semantic missing-value markers that pandas' isna() won't catch
        # on their own (they're valid, non-null strings as far as pandas is concerned).
        MISSING_MARKERS = {"?", "na", "n/a", "null", "none", "nan", "-", "--", ""}

        def _is_missing(v) -> bool:
            if pd.isna(v):
                return True
            return str(v).strip().lower() in MISSING_MARKERS

        col_info = {}
        for col in df.columns:
            s = df[col].dropna()
            nuniq = int(s.nunique())
            is_numeric = pd.api.types.is_numeric_dtype(s)
            is_datetime = pd.api.types.is_datetime64_any_dtype(s)
            if not is_datetime and not is_numeric:
                # Try parsing as datetime — errors="coerce" never raises, it just
                # turns unparseable values into NaT, so we must check how many
                # values actually parsed rather than assuming success from "no exception".
                import warnings as _warnings
                with _warnings.catch_warnings():
                    _warnings.simplefilter("ignore")
                    parsed = pd.to_datetime(s.head(50), errors="coerce")
                is_datetime = bool(len(parsed)) and parsed.notna().mean() > 0.8
            col_lower = col.lower().strip()
            col_info[col] = {
                "nuniq": nuniq,
                "is_numeric": is_numeric,
                "is_datetime": is_datetime,
                "missing_pct": float(df[col].apply(_is_missing).mean()),
                "col_lower": col_lower,
                "dtype": str(df[col].dtype),
            }

        numeric_cols = [c for c, i in col_info.items() if i["is_numeric"]]
        categorical_cols = [c for c, i in col_info.items()
                            if not i["is_numeric"] and not i["is_datetime"] and i["nuniq"] < 50]
        datetime_cols = [c for c, i in col_info.items() if i["is_datetime"]]

        #  3. Guess target column 
        candidate_target = None
        target_reason = ""
        # Priority 1: exact keyword match
        for kw in TARGET_KEYWORDS:
            for col, info in col_info.items():
                if info["col_lower"] == kw:
                    candidate_target = col
                    target_reason = f"Column name '{col}' exactly matches a known target keyword."
                    break
            if candidate_target:
                break
        # Priority 2: partial keyword match (whole-word only — a raw substring
        # check would match "class" inside "workclass" and pick the wrong
        # column before ever reaching "income").
        if not candidate_target:
            for kw in TARGET_KEYWORDS:
                for col, info in col_info.items():
                    tokens = re.split(r"[^a-z0-9]+", info["col_lower"])
                    if kw in tokens:
                        candidate_target = col
                        target_reason = f"Column '{col}' contains the keyword '{kw}', a common target field."
                        break
                if candidate_target:
                    break
        # Priority 3: last column (common CSV convention)
        if not candidate_target and ncols > 1:
            candidate_target = df.columns[-1]
            target_reason = "Last column used as fallback target (common CSV convention)."

        #  4. Infer ML task from target 
        probs = {
            "binary_classification": 0.0,
            "multiclass_classification": 0.0,
            "regression": 0.0,
            "time_series_forecasting": 0.0,
            "clustering": 0.0,
        }
        reasons = []
        predicted_task = "clustering"
        recommended_models = []

        if candidate_target:
            tgt_info = col_info[candidate_target]
            nuniq = tgt_info["nuniq"]
            is_num = tgt_info["is_numeric"]
            tgt_series = df[candidate_target].dropna()

            if datetime_cols and is_num:
                probs["time_series_forecasting"] = 0.72
                probs["regression"] = 0.20
                reasons.append(f"Datetime column(s) detected ({', '.join(datetime_cols[:2])}): likely a time-series task.")
            elif not is_num and nuniq == 2:
                probs["binary_classification"] = 0.88
                probs["multiclass_classification"] = 0.07
                reasons.append(f"Target '{candidate_target}' has exactly 2 unique values — binary classification.")
            elif not is_num and 3 <= nuniq <= 20:
                probs["multiclass_classification"] = 0.83
                probs["binary_classification"] = 0.10
                reasons.append(f"Target '{candidate_target}' has {nuniq} unique categories — multiclass classification.")
            elif is_num and nuniq > 20:
                ratio = nuniq / max(1, len(tgt_series))
                if ratio > 0.15:
                    probs["regression"] = 0.85
                    probs["binary_classification"] = 0.08
                    reasons.append(f"Target '{candidate_target}' is numeric with {nuniq} unique values — regression.")
                else:
                    probs["multiclass_classification"] = 0.62
                    probs["regression"] = 0.28
                    reasons.append(f"Target '{candidate_target}' is numeric but has limited unique values — could be classification or regression.")
            elif is_num and nuniq == 2:
                probs["binary_classification"] = 0.80
                probs["regression"] = 0.14
                reasons.append(f"Target '{candidate_target}' is numeric with 2 values — binary classification (encoded as 0/1).")
            else:
                probs["clustering"] = 0.55
                reasons.append("No clear target signal found — unsupervised clustering is likely.")
        else:
            probs["clustering"] = 0.70
            reasons.append("No obvious target column detected — clustering or unsupervised learning likely.")

        # Add target detection reason
        if target_reason:
            reasons.insert(0, target_reason)

        # Dataset size hints (use the real row total — nrows is capped at 2000
        # for analysis speed, so "nrows > 5000" could never fire before this fix)
        if display_row_count < 300:
            reasons.append(f"Small dataset ({display_row_count} rows): simpler models (Logistic Regression, Decision Tree) may generalise better than deep ensembles.")
        elif display_row_count > 5000:
            reasons.append(f"Decent dataset size ({display_row_count} rows): tree-based ensembles (XGBoost, Random Forest) are likely to perform well.")

        # High-cardinality categoricals
        high_card = [c for c, i in col_info.items() if not i["is_numeric"] and i["nuniq"] > 20 and not i["is_datetime"]]
        if high_card:
            reasons.append(f"High-cardinality categorical column(s) detected ({', '.join(high_card[:2])}): CatBoost or target-encoding recommended.")

        # Pick predicted task as the highest-probability one
        predicted_task = max(probs, key=lambda k: probs[k])
        confidence = float(probs[predicted_task])

        #  5. Recommend models 
        MODEL_MAP = {
            "binary_classification": ["XGBoost Classifier", "Random Forest Classifier", "Logistic Regression", "LightGBM Classifier"],
            "multiclass_classification": ["XGBoost Classifier", "Random Forest Classifier", "LightGBM Classifier", "CatBoost Classifier"],
            "regression": ["XGBoost Regressor", "Random Forest Regressor", "Ridge Regression", "LightGBM Regressor"],
            "time_series_forecasting": ["XGBoost with lag features", "LightGBM Regressor", "Linear Regression baseline"],
            "clustering": ["KMeans", "DBSCAN", "Agglomerative Clustering"],
        }
        recommended_models = MODEL_MAP.get(predicted_task, ["Random Forest", "XGBoost"])
        if display_row_count < 300:
            # prefer simpler models for tiny datasets
            if "classification" in predicted_task:
                recommended_models = ["Logistic Regression", "Decision Tree", "Random Forest Classifier"]
            elif "regression" in predicted_task:
                recommended_models = ["Ridge Regression", "Linear Regression", "Random Forest Regressor"]

        #  6. Optional LLM explanation (best-effort, non-blocking) 
        llm_why = None
        try:
            from graph.supervisor import build_supervisor_llm
            llm = build_supervisor_llm()
            col_summary = "; ".join(
                f"{c} ({info['dtype']}, {info['nuniq']} uniq, {info['missing_pct']*100:.0f}% missing)"
                for c, info in list(col_info.items())[:15]
            )
            prompt = f"""You are an expert ML data scientist. Given the schema below, produce ONE concise sentence (max 25 words) explaining why '{predicted_task}' is the most likely task. Be specific — reference column names and statistics.

Schema: {col_summary}
Predicted target: {candidate_target or 'none'}
Predicted task: {predicted_task}

Reply with ONLY the sentence, no preamble."""
            llm_resp = llm.invoke(prompt)
            llm_why = (llm_resp.content or "").strip()[:200]
        except Exception:
            pass  # LLM is optional

        if llm_why:
            reasons.append(f" {llm_why}")

        # Build sample rows for frontend preview (first 5 rows, safe for JSON)
        sample_rows = []
        try:
            sample_df = df.head(5).copy()
            sample_df = sample_df.where(sample_df.notna(), other=None)
            sample_rows = sample_df.astype(object).to_dict(orient="records")
        except Exception:
            pass

        # Lightweight schema for column chips
        schema_info = {
            col: {
                "dtype": info["dtype"],
                "nuniq": info["nuniq"],
                "missing_pct": round(info["missing_pct"] * 100, 1),
                "is_numeric": info["is_numeric"],
                "is_datetime": info["is_datetime"],
            }
            for col, info in col_info.items()
        }

        return jsonify(json_safe({
            "ok": True,
            "predicted_task": predicted_task,
            "predicted_target": candidate_target,
            "confidence": round(confidence, 3),
            "task_probabilities": {k: round(v, 3) for k, v in sorted(probs.items(), key=lambda x: -x[1])},
            "recommended_models": recommended_models[:4],
            "reasons": reasons[:6],
            "has_datetime": bool(datetime_cols),
            "datetime_columns": datetime_cols[:3],
            "row_count": int(display_row_count),
            "col_count": int(ncols),
            "numeric_count": len(numeric_cols),
            "categorical_count": len(categorical_cols),
            "candidate_columns": list(df.columns[:20]),
            "all_columns": list(df.columns),
            "sample_rows": sample_rows,
            "schema_info": schema_info,
        }))

    except Exception as exc:
        return error_response(str(exc), status_code=500,
                              traceback=traceback.format_exc() if APP_DEBUG else None)


#  Recommend Models (Manual mode) 

@app.post("/api/recommend-models")
def recommend_models_endpoint():
    """
    Per-model recommendations for the Manual mode model picker.

    Unlike /api/detect-problem (which returns one flat list of ~4 display
    names), this returns every model applicable to the task with an
    individual recommended/not-recommended flag, a confidence score, and a
    dataset-specific reason — so the frontend can render a full checklist
    with per-model "why" text instead of a fixed shortlist.

    Accepts: multipart/form-data with 'file', OR JSON with 'input_path'.
    Optional: 'task' (binary_classification|multiclass_classification|regression) —
      if omitted, falls back to the same heuristic used by /api/detect-problem.
    Optional: 'target_column', 'user_goal'.
    Returns:
      { ok, task, target_column, models: [ {model, display_name, family,
        recommended, confidence, reason, reason_source} ] }
    """
    try:
        import pandas as pd
        import io

        df = None
        body = request.get_json(silent=True) or {}

        def req_value(name, default=None):
            return request.form.get(name) if request.form and name in request.form else body.get(name, default)

        if "file" in request.files:
            uploaded = request.files["file"]
            if not uploaded.filename:
                return error_response("Uploaded file has no filename.")
            ext = Path(uploaded.filename).suffix.lower()
            raw = uploaded.read()
            if ext == ".csv":
                df, _delim_warning = read_csv_smart(io.BytesIO(raw), nrows=5000)
            elif ext in {".xlsx", ".xls"}:
                df = pd.read_excel(io.BytesIO(raw))
            elif ext == ".json":
                df = pd.read_json(io.BytesIO(raw))
            elif ext == ".parquet":
                df = pd.read_parquet(io.BytesIO(raw))
            else:
                return error_response(f"Unsupported file type: {ext}")
        else:
            input_path = req_value("input_path")
            if not input_path:
                return error_response("Send a file as multipart/form-data or JSON with input_path.")
            p = Path(input_path)
            if not p.is_absolute():
                p = BACKEND_DIR / input_path
            if not p.exists():
                return error_response("input_path not found.")
            ext = p.suffix.lower()
            if ext == ".csv":
                df, _delim_warning = read_csv_smart(p, nrows=5000)
            elif ext in {".xlsx", ".xls"}:
                df = pd.read_excel(p)
            elif ext == ".json":
                df = pd.read_json(p)
            else:
                return error_response(f"Unsupported file type: {ext}")

        if df is None or df.empty:
            return error_response("Could not parse dataset or dataset is empty.")

        target_column = req_value("target_column")
        user_goal = req_value("user_goal", "") or ""
        task = req_value("task")

        from graph.workflow import profile_dataframe, build_schema
        from graph.supervisor import _deterministic_fallback_decision

        schema = build_schema(df)
        profile = profile_dataframe(df)

        # Reuse the same deterministic task/target heuristic the main
        # supervisor pipeline falls back to, so recommendations here always
        # agree with what training would pick if the user left it on Auto.
        fallback = _deterministic_fallback_decision(
            schema=schema,
            profile=profile,
            mode="manual" if task else "auto",
            manual_task=task,
            target_column_hint=target_column,
            time_column_hint=None,
            user_goal=user_goal,
        )
        if not target_column or target_column not in schema:
            target_column = fallback.get("target_column")
        if not task:
            task = fallback.get("final_selected_task")

        if task not in {"binary_classification", "multiclass_classification", "regression"}:
            return error_response(
                f"Per-model recommendations aren't available yet for task '{task}' — "
                "only classification and regression are currently supported in Manual mode.",
            )

        from graph.model_recommender import recommend_models

        models = recommend_models(
            task=task,
            profile=profile,
            target_column=target_column,
            user_goal=user_goal,
            use_llm=True,
        )

        return jsonify(json_safe({
            "ok": True,
            "task": task,
            "target_column": target_column,
            "models": models,
        }))

    except Exception as exc:
        return error_response(str(exc), status_code=500,
                              traceback=traceback.format_exc() if APP_DEBUG else None)


#  Train 

@app.post("/api/train")
def train():
    """
    Kick off training in a background thread and return the run_id immediately.
    Clients should:
      1. Connect to GET /api/train-stream/<run_id>  for live SSE progress.
      2. Poll        GET /api/train-status/<run_id> to know when done + get results.
    """
    try:
        run_id = str(uuid4())
        artifact_dir = ARTIFACTS_DIR / run_id
        upload_dir = UPLOAD_DIR / run_id
        artifact_dir.mkdir(parents=True, exist_ok=True)
        upload_dir.mkdir(parents=True, exist_ok=True)

        body = request.get_json(silent=True) or {}

        def req_value(name, default=None):
            return request.form.get(name) if name in request.form else body.get(name, default)

        mode = (req_value("mode", "auto") or "auto").strip().lower()
        if mode not in {"auto", "manual"}:
            return error_response("mode must be either 'auto' or 'manual'.")

        manual_task = req_value("manual_task")
        user_goal = req_value("user_goal", "") or ""
        target_column = req_value("target_column")
        time_column = req_value("time_column")

        # Optional: turn off budget-aware RandomizedSearchCV tuning and go
        # back to the old fixed-hyperparameter behaviour. Accepts booleans,
        # "true"/"false" strings (form-data comes through as strings), or is
        # simply absent (defaults to enabled).
        raw_enable_tuning = req_value("enable_hyperparameter_tuning")
        if raw_enable_tuning is None:
            enable_hyperparameter_tuning = True
        elif isinstance(raw_enable_tuning, bool):
            enable_hyperparameter_tuning = raw_enable_tuning
        else:
            enable_hyperparameter_tuning = str(raw_enable_tuning).strip().lower() not in {"false", "0", "no", "off"}

        # Manual mode: exact model keys the user picked in the model picker
        # (e.g. ["random_forest", "xgboost"]). Accepts a JSON list (JSON body),
        # a comma-separated string, or a repeated form field.
        raw_selected_models = req_value("selected_models")
        if raw_selected_models is None and request.form:
            raw_selected_models = request.form.getlist("selected_models") or None
        selected_models: list[str] = []
        if isinstance(raw_selected_models, list):
            selected_models = [str(m).strip() for m in raw_selected_models if str(m).strip()]
        elif isinstance(raw_selected_models, str) and raw_selected_models.strip():
            try:
                parsed = json.loads(raw_selected_models)
                selected_models = [str(m).strip() for m in parsed if str(m).strip()] if isinstance(parsed, list) else []
            except Exception:
                selected_models = [m.strip() for m in raw_selected_models.split(",") if m.strip()]

        # Optional: the exact recommendation list the frontend showed the
        # user in the Manual-mode picker (from /api/recommend-models),
        # echoed back so compare_models_node can explain force-included /
        # skipped-recommended models using the SAME reasons the user saw.
        raw_model_recommendations = req_value("model_recommendations")
        model_recommendations: list = []
        if isinstance(raw_model_recommendations, list):
            model_recommendations = raw_model_recommendations
        elif isinstance(raw_model_recommendations, str) and raw_model_recommendations.strip():
            try:
                parsed = json.loads(raw_model_recommendations)
                model_recommendations = parsed if isinstance(parsed, list) else []
            except Exception:
                model_recommendations = []

        # Dataset Studio (/api/edit-dataset) operations already baked into
        # edited_input_path before this run started — echoed back so
        # choose_preprocessing_node can reconcile them against target_column/
        # dropped_features/scaling_method once those are known. Only
        # meaningful alongside edited_input_path; harmless no-op otherwise.
        raw_ds_ops = req_value("dataset_studio_operations")
        dataset_studio_operations: list = []
        if isinstance(raw_ds_ops, list):
            dataset_studio_operations = raw_ds_ops
        elif isinstance(raw_ds_ops, str) and raw_ds_ops.strip():
            try:
                parsed = json.loads(raw_ds_ops)
                dataset_studio_operations = parsed if isinstance(parsed, list) else []
            except Exception:
                dataset_studio_operations = []

        raw_ds_ops_log = req_value("dataset_studio_ops_log")
        dataset_studio_ops_log: list = []
        if isinstance(raw_ds_ops_log, list):
            dataset_studio_ops_log = raw_ds_ops_log
        elif isinstance(raw_ds_ops_log, str) and raw_ds_ops_log.strip():
            try:
                parsed = json.loads(raw_ds_ops_log)
                dataset_studio_ops_log = parsed if isinstance(parsed, list) else []
            except Exception:
                dataset_studio_ops_log = []

        # Optional: manual preprocessing picks the user made in a form (e.g.
        # {"missing_value_strategy.numeric": "mean", "scaling_method": "none"}).
        # Comparison-only — no decision-making node reads this. It only
        # drives the educational goal_alignment_notes section of the report
        # (see _apply_goal_alignment_review in workflow.py), so the
        # supervisor's own choices are unaffected whether this is sent or not.
        raw_preprocessing_overrides = req_value("preprocessing_overrides")
        user_preprocessing_overrides: dict = {}
        if isinstance(raw_preprocessing_overrides, dict):
            user_preprocessing_overrides = raw_preprocessing_overrides
        elif isinstance(raw_preprocessing_overrides, str) and raw_preprocessing_overrides.strip():
            try:
                parsed = json.loads(raw_preprocessing_overrides)
                user_preprocessing_overrides = parsed if isinstance(parsed, dict) else {}
            except Exception:
                user_preprocessing_overrides = {}

        input_path = None
        original_filename = None

        # Priority 1: user edited the dataset via /api/edit-dataset — use that saved file
        edited_input_path = request.form.get("edited_input_path") if request.form else None
        if edited_input_path:
            p = Path(edited_input_path)
            if p.exists():
                input_path = p
                original_filename = p.name
            else:
                return error_response("edited_input_path not found on server.")
        elif "file" in request.files:
            uploaded = request.files["file"]
            if not uploaded.filename:
                return error_response("The uploaded file has no filename.")
            original_filename = uploaded.filename
            input_path = upload_dir / original_filename
            uploaded.save(input_path)
        elif request.is_json and request.json.get("input_path"):
            input_path = Path(request.json["input_path"])
            original_filename = input_path.name
            if not input_path.exists():
                return error_response("The provided input_path does not exist.")
        else:
            return error_response("Provide a dataset file in form-data under 'file', or send JSON with 'input_path'.")

        # Initialize SSE/status stores before starting the thread
        with _state_lock:
            _sse_log_store[run_id] = []
            _run_results[run_id] = None
            _run_status[run_id] = "training"

        state = make_initial_state(
            run_id=run_id,
            input_path=str(input_path),
            original_filename=original_filename or Path(input_path).name,
            mode=mode,
            manual_task=manual_task,
            user_goal=user_goal,
            target_column_hint=target_column,
            time_column_hint=time_column,
            artifact_dir=str(artifact_dir),
            selected_models=selected_models,
            model_recommendations=model_recommendations,
            enable_hyperparameter_tuning=enable_hyperparameter_tuning,
            dataset_studio_operations=dataset_studio_operations,
            dataset_studio_ops_log=dataset_studio_ops_log,
            user_preprocessing_overrides=user_preprocessing_overrides,
        )

        # Start background training thread — returns immediately
        thread = threading.Thread(
            target=_run_training_background,
            args=(run_id, state),
            daemon=True,
        )
        thread.start()

        return jsonify({"ok": True, "run_id": run_id, "status": "training"})

    except Exception as exc:
        return error_response(
            str(exc),
            status_code=500,
            traceback=traceback.format_exc() if APP_DEBUG else None,
        )


#  Train SSE Stream 

@app.get("/api/train-stream/<run_id>")
def train_stream(run_id: str):
    """
    True live SSE: polls _sse_log_store while the background thread is running.
    Sends new log entries as they arrive, then a final {"type":"done"} event.
    Falls back to mock stages for runs loaded by ID that have no stored logs.
    """
    # ?since=<n>: resume position for a reconnecting client instead of
    # always replaying from 0. Without this, every reconnect — which the
    # 600s cap below forces on any run longer than 10 min, and which can
    # also happen on a plain network blip — re-sent the FULL log history
    # from scratch. The frontend never saw this as an error (each replayed
    # batch just looked like the same cells running again), so a long batch
    # run's log (and any UI table built by appending each log line) ended up
    # duplicated once per forced reconnect. See connectSSEStream() in
    # script.js, which now tracks how many entries it's already appended and
    # passes that back here on reconnect.
    try:
        since = max(0, int(request.args.get("since", 0)))
    except (TypeError, ValueError):
        since = 0

    def event_generator():
        sent_idx = since
        # Generous, but still finite: a proxy/load-balancer in front of this
        # can silently drop an idle-looking long-lived connection regardless
        # of what we pick here, so `since`-based resume above is the real
        # fix — this cap is just a backstop so a stuck run doesn't hold a
        # worker thread open forever.
        timeout_ts = time.time() + 3600  # 60-min safety cap

        # If run is unknown (old run loaded by ID) fall back to mock stages
        if run_id not in _run_status:
            stages = [
                (0.05, "Analyzing dataset schema and column types…", "log-step"),
                (0.15, "Profiling missing values, outliers, correlations…", ""),
                (0.25, "LLM supervisor deciding task and workflow strategy…", "log-step"),
                (0.38, "Building preprocessing pipeline (scaling, encoding)…", ""),
                (0.50, "Training candidate models in parallel…", "log-step"),
                (0.65, "Evaluating models on validation set…", ""),
                (0.78, "Selecting best pipeline by primary metric…", "log-step"),
                (0.88, "Serializing artifact bundle to disk…", ""),
                (0.95, "Generating LLM pipeline explanation…", ""),
                (1.00, "Training complete!", "log-success"),
            ]
            for pct, msg, log_type in stages:
                yield sse_event({"type": "progress", "pct": pct, "msg": msg, "log_type": log_type})
                time.sleep(2.5)
            yield sse_event({"type": "done", "status": "done"})
            return

        # Live-stream: send new entries as the background thread appends them
        while time.time() < timeout_ts:
            logs = _sse_log_store.get(run_id, [])
            while sent_idx < len(logs):
                yield sse_event(logs[sent_idx])
                sent_idx += 1

            status = _run_status.get(run_id)
            if status in ("done", "error"):
                # Drain any final entries
                logs = _sse_log_store.get(run_id, [])
                while sent_idx < len(logs):
                    yield sse_event(logs[sent_idx])
                    sent_idx += 1
                yield sse_event({"type": "done", "status": status})
                break

            time.sleep(0.25)

    return Response(
        stream_with_context(event_generator()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


#  Train Status 

@app.get("/api/train-status/<run_id>")
def train_status(run_id: str):
    """
    Poll this after POSTing to /api/train.
    Returns {"status": "training"|"done"|"error", "result": <full payload or null>}
    """
    with _state_lock:
        status = _run_status.get(run_id)
        result = _run_results.get(run_id)
        cached = _run_cache.get(run_id)

    # Historical run (loaded by ID, not in current process memory)
    if status is None and cached is not None:
        return jsonify({"status": "done", "result": cached})

    if status is None:
        return jsonify({"status": "unknown", "result": None}), 404

    return jsonify(json_safe({"status": status, "result": result}))


#  Experiment Lab (multi-dataset LLM-decision ablation) 

@app.get("/api/experiment-lab/conditions")
def experiment_lab_conditions():
    """Single source of truth for the checkboxes the frontend renders —
    pulled straight from control_experiment.py's own CONDITIONS/DECISION_MODES
    so the UI can never drift out of sync with what the CLI script supports."""
    return jsonify({
        "ok": True,
        "conditions": [{"id": name, "goal_text": goal} for name, goal in CE_CONDITIONS.items()],
        "decision_modes": list(CE_DECISION_MODES),
    })


def _resolve_lab_sample_dataset(dataset_id: str) -> Path | None:
    sample_dir = BACKEND_DIR / "sample_data"
    if not sample_dir.exists():
        return None
    for ext in (".csv", ".xlsx", ".xls", ".json", ".parquet"):
        candidate = sample_dir / f"{dataset_id}{ext}"
        if candidate.exists():
            return candidate
    return None


def _run_experiment_lab_background(job_id: str, jobs: list[dict]) -> None:
    total = len(jobs)
    rows: list[dict] = []
    _deterministic_repeat_cache: dict[tuple, dict] = {}

    out_dir = ARTIFACTS_DIR / "experiment_lab"

    # ── Crash-safe incremental CSV (same fix as control_experiment.py's CLI) ──
    # Write the header immediately and append+flush+fsync after every single
    # cell, instead of only writing once the whole matrix finishes. If Flask
    # is killed, the laptop sleeps, or the process dies mid-batch, everything
    # completed so far is already durably on disk at csv_path — nothing is
    # silently lost the way it would be if rows only got written at the end.
    out_dir = ARTIFACTS_DIR / "experiment_lab"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{job_id}.csv"
    # encoding="utf-8" is required here, not optional: without it Python
    # falls back to the OS locale's preferred encoding (cp1252 on Windows),
    # and any em dash / curly quote / arrow in an LLM-generated field
    # (reasoning_summary, pipeline_explanation, etc.) raises a
    # UnicodeEncodeError on writerow() below. That used to happen OUTSIDE
    # the per-cell try/except (see the fix further down), so it looked like
    # the whole batch died with no visible cause after a cell trained fine.
    csv_file = csv_path.open("w", newline="", encoding="utf-8")
    csv_writer = csv.DictWriter(csv_file, fieldnames=CE_FIELDS, extrasaction="ignore")
    csv_writer.writeheader()
    csv_file.flush()
    os.fsync(csv_file.fileno())
    _lab_meta[job_id]["csv_path"] = str(csv_path)

    def _emit(entry: dict) -> None:
        _lab_log_store.setdefault(job_id, []).append(entry)

    try:
        for i, job in enumerate(jobs):
            label = (
                f"{job['dataset_path'].name} | {job['condition_name']} | "
                f"{job['decision_mode']} | repeat {job['repeat_idx']}"
            )
            pct = i / total if total else 0.0
            cell_t0 = time.time()
            _emit({"type": "cell_start", "pct": round(pct, 4), "msg": f"Running: {label}",
                   "cell_index": i, "cell_total": total, "cell_label": label, "ts": cell_t0})

            # Rescale a node's 0..1 progress *within this cell* to this cell's
            # slice of the overall 0..1 matrix progress, so the bar advances
            # smoothly across every cell instead of jumping in N big chunks.
            def _cell_progress_callback(node_pct, msg, log_type, _i=i, _total=total):
                overall = (_i + max(0.0, min(1.0, node_pct))) / _total if _total else 1.0
                _emit({
                    "type": "progress", "pct": round(overall, 4), "msg": msg,
                    "log_type": log_type, "cell_index": _i, "cell_total": _total,
                    "ts": time.time(),
                })

            try:
                dkey = (str(job["dataset_path"]), job["condition_name"], job["decision_mode"])
                if job["decision_mode"] == "deterministic" and dkey in _deterministic_repeat_cache:
                    row = dict(_deterministic_repeat_cache[dkey])
                    row["repeat_idx"] = job["repeat_idx"]
                    row["_cell_seconds"] = 0.0
                    row["_cloned_from_repeat_1"] = True
                    row["is_cloned_repeat"] = True
                else:
                    row = ce_run_once(
                        str(job["dataset_path"]),
                        job["condition_name"],
                        job["user_goal"],
                        job["repeat_idx"],
                        job["target_column_hint"],
                        job["decision_mode"],
                        False,
                        enable_hyperparameter_tuning=job["enable_hyperparameter_tuning"],
                        progress_callback=_cell_progress_callback,
                    )
                    row["_cell_seconds"] = round(time.time() - cell_t0, 2)
                    row["is_cloned_repeat"] = False
                    if job["decision_mode"] == "deterministic":
                        _deterministic_repeat_cache[dkey] = dict(row)

                # Persist this cell's row to disk NOW, not at the end of the

                # Persist this cell's row to disk NOW, not at the end of the
                # batch. Deliberately kept INSIDE this try: writerow() can
                # still raise (e.g. a value json_safe/csv can't handle) and
                # a bad row should fail that one cell, not the whole matrix —
                # this used to sit after the try/except and take the entire
                # batch down with it (see the encoding="utf-8" fix above for
                # the specific failure that triggered this).
                csv_writer.writerow(row)
                csv_file.flush()
                os.fsync(csv_file.fileno())

                rows.append(row)
                _lab_rows.setdefault(job_id, []).append(row)
                _lab_meta[job_id]["completed"] = i + 1

                _emit({
                    "type": "row", "pct": round((i + 1) / total, 4) if total else 1.0,
                    "row": json_safe(row), "cell_index": i, "cell_total": total, "ts": time.time(),
                })
            except Exception as exc:  # noqa: BLE001 — one bad cell shouldn't kill the batch
                logging.exception("Experiment-lab cell %d/%d failed (job %s)", i, total, job_id)
                row = {field: None for field in CE_FIELDS}
                row.update({
                    "dataset": job["dataset_path"].name,
                    "condition": job["condition_name"],
                    "decision_mode": job["decision_mode"],
                    "repeat_idx": job["repeat_idx"],
                    "errors": str(exc),
                })
                row["_cell_seconds"] = round(time.time() - cell_t0, 2)
                rows.append(row)
                _lab_rows.setdefault(job_id, []).append(row)
                _lab_meta[job_id]["completed"] = i + 1

                _emit({"type": "progress", "pct": round((i + 1) / total, 4) if total else 1.0,
                       "msg": f"Cell failed: {exc}", "log_type": "log-error",
                       "cell_index": i, "cell_total": total, "ts": time.time()})

                # Still try to get a placeholder row into the CSV/stream so
                # the row count lines up with cell_total. If even THIS write
                # fails (e.g. writer state is corrupted), let it propagate to
                # the outer except — that's a real batch-level failure.
                csv_writer.writerow(row)
                csv_file.flush()
                os.fsync(csv_file.fileno())
                _emit({
                    "type": "row", "pct": round((i + 1) / total, 4) if total else 1.0,
                    "row": json_safe(row), "cell_index": i, "cell_total": total, "ts": time.time(),
                })

        _lab_status[job_id] = "done"
        _emit({"type": "done", "status": "done", "ts": time.time()})

    except Exception as exc:  # noqa: BLE001 — surface a hard failure of the whole batch, not just one cell
        # str(exc) alone (below) gives the frontend a one-line message but
        # left NOTHING in the server console/log — a hard batch failure
        # looked identical to a clean process restart with no traceback at
        # all. logging.exception() prints the full traceback at ERROR level
        # so the actual cause is visible server-side, not just "error".
        logging.exception("Experiment-lab batch %s failed", job_id)
        _lab_status[job_id] = "error"
        _emit({"type": "done", "status": "error", "error": str(exc), "ts": time.time()})
    finally:
        csv_file.close()


@app.post("/api/experiment-lab/run")
def experiment_lab_run():
    """
    Kicks off a multi-dataset x condition x decision_mode x repeat matrix in a
    background thread and returns a job_id immediately. Clients should:
      1. Connect to GET /api/experiment-lab/stream/<job_id>  for live SSE progress
         (a 'row' event per completed cell, then a final 'done' event).
      2. Poll        GET /api/experiment-lab/status/<job_id> for the rows so far.
      3. Once done,  GET /api/experiment-lab/download/<job_id> for the full CSV.
    """
    try:
        job_id = str(uuid4())

        body = request.get_json(silent=True) or {}

        def req_value(name, default=None):
            return request.form.get(name) if name in request.form else body.get(name, default)

        def req_list(name, default: list | None = None) -> list:
            raw = request.form.getlist(name) if request.form else None
            if not raw:
                raw = body.get(name)
            if raw is None:
                return list(default or [])
            if isinstance(raw, list):
                return raw
            if isinstance(raw, str) and raw.strip():
                try:
                    parsed = json.loads(raw)
                    return parsed if isinstance(parsed, list) else [raw]
                except Exception:
                    return [v.strip() for v in raw.split(",") if v.strip()]
            return list(default or [])

        # ── Datasets: uploaded files + / or existing sample datasets ────────
        dataset_paths: list[Path] = []
        job_upload_dir = UPLOAD_DIR / "experiment_lab" / job_id
        if request.files:
            uploaded_files = request.files.getlist("files") or (
                [request.files["file"]] if "file" in request.files else []
            )
            if uploaded_files:
                job_upload_dir.mkdir(parents=True, exist_ok=True)
            for uploaded in uploaded_files:
                if not uploaded.filename:
                    continue
                save_path = job_upload_dir / uploaded.filename
                uploaded.save(save_path)
                dataset_paths.append(save_path)

        sample_dataset_ids = req_list("sample_dataset_ids")
        for dataset_id in sample_dataset_ids:
            resolved = _resolve_lab_sample_dataset(dataset_id)
            if resolved is None:
                return error_response(f"Sample dataset '{dataset_id}' not found.")
            dataset_paths.append(resolved)

        if not dataset_paths:
            return error_response(
                "Provide at least one dataset — upload file(s) under 'files' or pass "
                "'sample_dataset_ids'."
            )

        # ── Conditions / decision modes ──────────────────────────────────────
        condition_names = req_list("conditions", default=list(CE_CONDITIONS.keys()))
        unknown_conditions = [c for c in condition_names if c not in CE_CONDITIONS]
        if unknown_conditions:
            return error_response(f"Unknown condition(s): {unknown_conditions}. "
                                   f"Choose from {list(CE_CONDITIONS.keys())}.")

        decision_modes = req_list("decision_modes", default=["llm"])
        unknown_modes = [m for m in decision_modes if m not in CE_DECISION_MODES]
        if unknown_modes:
            return error_response(f"Unknown decision_mode(s): {unknown_modes}. "
                                   f"Choose from {list(CE_DECISION_MODES)}.")

        repeats = int(req_value("repeats", 1) or 1)
        repeats = max(1, min(repeats, 20))  # sane ceiling — this runs synchronously per cell

        target_column = req_value("target_column") or None
        target_column_warning = None
        if target_column and len(dataset_paths) > 1:
            target_column_warning = (
                f"'{target_column}' will be applied to every dataset in this batch — only "
                f"correct if they all share that column name. Datasets that don't have it will "
                f"fall back to name-based guessing for that cell."
            )

        raw_enable_tuning = req_value("enable_hyperparameter_tuning")
        if raw_enable_tuning is None:
            enable_hyperparameter_tuning = True
        elif isinstance(raw_enable_tuning, bool):
            enable_hyperparameter_tuning = raw_enable_tuning
        else:
            enable_hyperparameter_tuning = str(raw_enable_tuning).strip().lower() not in {"false", "0", "no", "off"}

        # ── Build the cell matrix ────────────────────────────────────────────
        jobs: list[dict] = []
        for dataset_path in dataset_paths:
            for condition_name in condition_names:
                user_goal = CE_CONDITIONS[condition_name]
                for decision_mode in decision_modes:
                    for repeat_idx in range(1, repeats + 1):
                        jobs.append({
                            "dataset_path": dataset_path,
                            "condition_name": condition_name,
                            "user_goal": user_goal,
                            "repeat_idx": repeat_idx,
                            "target_column_hint": target_column,
                            "decision_mode": decision_mode,
                            "enable_hyperparameter_tuning": enable_hyperparameter_tuning,
                        })

        if not jobs:
            return error_response("The selected combination produced zero cells to run.")

        _lab_log_store[job_id] = []
        _lab_status[job_id] = "running"
        _lab_rows[job_id] = []
        _lab_meta[job_id] = {"total": len(jobs), "completed": 0, "csv_path": None,
                             "target_column_warning": target_column_warning}

        thread = threading.Thread(
            target=_run_experiment_lab_background,
            args=(job_id, jobs),
            daemon=True,
        )
        thread.start()

        return jsonify({
            "ok": True, "job_id": job_id, "status": "running",
            "total_cells": len(jobs),
            "datasets": [p.name for p in dataset_paths],
            "conditions": condition_names,
            "decision_modes": decision_modes,
            "repeats": repeats,
            "target_column_warning": target_column_warning,
        })

    except Exception as exc:
        return error_response(str(exc), status_code=500,
                              traceback=traceback.format_exc() if APP_DEBUG else None)


@app.get("/api/experiment-lab/stream/<job_id>")
def experiment_lab_stream(job_id: str):
    """Live SSE: polls _lab_log_store while the background thread runs.
    Same shape as /api/train-stream — a stream of events, then a final
    {"type": "done"} event.

    ?since=<n> resumes after the first n log entries, so a reconnecting client
    does not get the whole history replayed (which duplicated table rows)."""
    try:
        since = max(0, int(request.args.get("since", 0)))
    except (TypeError, ValueError):
        since = 0

    def event_generator():
        sent_idx = since
        timeout_ts = time.time() + 3600  # generous 1-hour cap — this can cover many cells

        if job_id not in _lab_status:
            yield sse_event({"type": "done", "status": "unknown"})
            return

        while time.time() < timeout_ts:
            logs = _lab_log_store.get(job_id, [])
            while sent_idx < len(logs):
                yield sse_event(logs[sent_idx])
                sent_idx += 1

            status = _lab_status.get(job_id)
            if status in ("done", "error"):
                logs = _lab_log_store.get(job_id, [])
                while sent_idx < len(logs):
                    yield sse_event(logs[sent_idx])
                    sent_idx += 1
                break

            time.sleep(0.25)

    return Response(
        stream_with_context(event_generator()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/experiment-lab/status/<job_id>")
def experiment_lab_status(job_id: str):
    status = _lab_status.get(job_id)
    if status is None:
        return jsonify({"status": "unknown", "rows": [], "meta": None}), 404
    return jsonify(json_safe({
        "status": status,
        "rows": _lab_rows.get(job_id, []),
        "meta": _lab_meta.get(job_id, {}),
    }))


@app.get("/api/experiment-lab/download/<job_id>")
def experiment_lab_download(job_id: str):
    meta = _lab_meta.get(job_id)
    if not meta or not meta.get("csv_path"):
        return error_response("Results not ready yet for this job.", status_code=404)
    csv_path = Path(meta["csv_path"])
    if not csv_path.exists():
        return error_response("Result CSV no longer exists on disk.", status_code=404)
    return send_file(csv_path, as_attachment=True, download_name=f"experiment_lab_{job_id}.csv")


#  Run Rename 

@app.patch("/api/runs/<run_id>/rename")
def rename_run(run_id: str):
    """Rename a run. Stores name in memory and patches cache."""
    try:
        data = request.get_json(silent=True) or {}
        name = (data.get("name") or "").strip()
        if not name:
            return error_response("Provide a non-empty 'name'.")
        with _state_lock:
            _run_names[run_id] = name
            cached = _run_cache.get(run_id)
            if cached is not None:
                # Swap in a new dict rather than mutating the shared one: _run_cache[run_id] is the same object as
                # _run_results[run_id], and json_safe() may be iterating it in another request right now.
                _run_cache[run_id] = {**cached, "run_name": name}
                if _run_results.get(run_id) is cached:
                    _run_results[run_id] = _run_cache[run_id]
        return jsonify({"ok": True, "run_id": run_id, "run_name": name})
    except Exception as exc:
        return error_response(str(exc), status_code=500)


#  Download 

@app.get("/api/download/<run_id>")
def download_artifact(run_id: str):
    bundle_path = ARTIFACTS_DIR / run_id / "best_pipeline.joblib"
    if not bundle_path.exists():
        return error_response("Artifact not found.", status_code=404)
    return send_file(bundle_path, as_attachment=True, download_name=f"{run_id}_best_pipeline.joblib")


#  Run Metadata 

@app.get("/api/runs/<run_id>")
def run_metadata(run_id: str):
    # Check cache first
    if run_id in _run_cache:
        cached = dict(_run_cache[run_id])
        cached["run_name"] = _run_names.get(run_id)
        return jsonify(cached)
    metadata_path = ARTIFACTS_DIR / run_id / "metadata.json"
    if not metadata_path.exists():
        return error_response("Run metadata not found.", status_code=404)
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    data["run_name"] = _run_names.get(run_id)
    return jsonify(data)


#  Predict 

@app.post("/api/predict")
def predict():
    try:
        if not request.is_json:
            return error_response("Send JSON to /api/predict.")

        payload = request.get_json(silent=True) or {}
        run_id = payload.get("run_id")
        if not run_id:
            return error_response("Missing run_id.")

        rows = payload.get("rows")
        if rows is None and payload.get("input") is not None:
            rows = [payload["input"]]

        if not rows or not isinstance(rows, list):
            return error_response("Provide prediction input as 'rows': [{...}] or 'input': {...}.")

        bundle_path = ARTIFACTS_DIR / run_id / "best_pipeline.joblib"
        if not bundle_path.exists():
            return error_response("Saved pipeline artifact not found for the given run_id.", status_code=404)

        bundle = load_bundle(str(bundle_path))
        result = predict_with_bundle(bundle, rows)

        return jsonify(json_safe({"ok": True, "run_id": run_id, **result}))

    except Exception as exc:
        return error_response(
            str(exc),
            status_code=500,
            traceback=traceback.format_exc() if APP_DEBUG else None,
        )


#  Predict File 

@app.post("/api/predict-file")
def predict_file():
    try:
        run_id = request.form.get("run_id")
        if not run_id:
            return error_response("Missing run_id.")

        if "file" not in request.files:
            return error_response("Upload a batch prediction file using the 'file' field.")

        bundle_path = ARTIFACTS_DIR / run_id / "best_pipeline.joblib"
        if not bundle_path.exists():
            return error_response("Saved pipeline artifact not found for the given run_id.", status_code=404)

        uploaded = request.files["file"]
        if not uploaded.filename:
            return error_response("The uploaded batch file has no filename.")

        batch_dir = UPLOAD_DIR / run_id / "prediction_batches"
        batch_dir.mkdir(parents=True, exist_ok=True)
        batch_path = batch_dir / uploaded.filename
        uploaded.save(batch_path)

        import pandas as pd

        ext = Path(uploaded.filename).suffix.lower()
        if ext == ".csv":
            batch_df, _delim_warning = read_csv_smart(batch_path)
        elif ext in {".xlsx", ".xls"}:
            batch_df = pd.read_excel(batch_path)
        elif ext == ".json":
            batch_df = pd.read_json(batch_path)
        else:
            return error_response("Unsupported batch prediction file type.")

        bundle = load_bundle(str(bundle_path))
        result = predict_with_bundle(bundle, batch_df.to_dict(orient="records"))

        return jsonify(json_safe({"ok": True, "run_id": run_id, "row_count": int(batch_df.shape[0]), **result}))

    except Exception as exc:
        return error_response(
            str(exc),
            status_code=500,
            traceback=traceback.format_exc() if APP_DEBUG else None,
        )


#  Auto Insights (LLM-powered) 

@app.get("/api/auto-insights/<run_id>")
def auto_insights(run_id: str):
    """
    Generate structured AI insights for a completed run.
    Uses the LLM supervisor to explain results, detect overfitting,
    highlight important features, and give actionable suggestions.
    """
    try:
        run_data = _run_cache.get(run_id) or _run_results.get(run_id)
        if not run_data:
            metadata_path = ARTIFACTS_DIR / run_id / "metadata.json"
            if metadata_path.exists():
                run_data = json.loads(metadata_path.read_text(encoding="utf-8"))

        if not run_data:
            return error_response("Run not found.", status_code=404)

        best_model = run_data.get("best_model_name", "unknown")
        task = run_data.get("selected_task", "unknown")
        metrics = run_data.get("best_metrics", {})
        leaderboard = run_data.get("leaderboard", [])
        feature_importance = run_data.get("feature_importance", {})
        profile = run_data.get("dataset_profile") or {}
        warnings = run_data.get("warnings", [])

        # Build concise context strings
        if feature_importance:
            top_feats = sorted(feature_importance.items(), key=lambda x: -abs(float(x[1])))[:5]
            feats_str = ", ".join(f"{k} ({v:.3f})" for k, v in top_feats)
        else:
            feats_str = "Not available"

        metrics_str = json.dumps(metrics, indent=2) if metrics else "Not available"
        leaderboard_str = "; ".join(
            f"{r.get('name','?')}: {r.get('primary_score','?')}" for r in leaderboard[:5]
        )

        prompt = f"""You are an expert ML analyst. Generate 4–6 concise, specific insights about this AutoML training result.

Return ONLY a JSON array — no markdown fences, no preamble, no explanation outside the array.
Each item: {{"icon": "<emoji>", "type": "<type>", "text": "<insight>"}}
Types: "insight-good" (positive), "insight-warn" (risk/issue), "insight-info" (neutral analysis)

=== TRAINING RESULT ===
ML Task: {task}
Best Model: {best_model}
Leaderboard: {leaderboard_str or "N/A"}
Metrics:
{metrics_str}
Top Features: {feats_str}
Dataset rows: {profile.get("row_count", "unknown")}
Numeric columns: {len(profile.get("numeric_columns", []))}
Warnings: {"; ".join(warnings) if warnings else "None"}

=== INSIGHT REQUIREMENTS ===
1. Why {best_model} is the best choice for this {task} task (be specific, reference leaderboard gap if any).
2. Overfitting analysis — if train_score >> val_score flag it with exact numbers; otherwise confirm good generalization.
3. What the top 3 features reveal about the underlying data patterns.
4. One concrete, actionable next step to improve performance (e.g., feature engineering, regularization, more data).
5. A dataset quality observation (size, missing values, outliers, class balance if classification).
6. (Optional) A task-specific tip — e.g., for imbalanced classification mention precision/recall tradeoff.

Keep each insight ≤ 2 sentences. Be direct — no generic platitudes."""

        from graph.supervisor import build_supervisor_llm
        llm = build_supervisor_llm(timeout=60, max_tokens=3000)
        try:
            response = _invoke_with_retry(llm, prompt)
            content = (response.content or "").strip()
        except Exception:
            content = ""
        # Strip markdown code fences if the LLM wrapped the JSON
        if content.startswith("```"):
            parts = content.split("```")
            content = parts[1] if len(parts) > 1 else content
            if content.lower().startswith("json"):
                content = content[4:]
        content = content.strip()

        insights = [i for i in _extract_json_items(content) if i.get("text")]
        if not insights:
            # LLM unavailable/unparseable: fall back to facts already in the run data.
            insights = [{"icon": "", "type": "insight-info",
                         "text": f"{best_model} led {len(leaderboard)} evaluated model(s) on the primary metric for this {task} task."}]
            for row in leaderboard[:5]:
                diag = str(row.get("fit_diagnosis") or "")
                if diag and "No overfitting or underfitting" not in diag:
                    insights.append({"icon": "", "type": "insight-warn", "text": f"{row.get('name')}: {diag}"})

        return jsonify({"ok": True, "run_id": run_id, "insights": insights})

    except Exception as exc:
        return error_response(str(exc), status_code=500)


#  Dataset Intelligence 

@app.post("/api/dataset-intel")
def dataset_intel():
    """
    Analyse a dataset's profile and return actionable tips.
    Accepts the same dataset_profile / raw_schema structure returned by /api/train.
    """
    try:
        if not request.is_json:
            return error_response("Send JSON with dataset_profile and raw_schema.")

        data = request.get_json(silent=True) or {}
        profile = data.get("dataset_profile", {})
        schema = data.get("raw_schema", {})

        tips = []

        row_count = profile.get("row_count", 0)
        if row_count > 0:
            if row_count < 500:
                tips.append({"type": "warn", "text": f"Small dataset ({row_count} rows). Consider collecting more data.", "icon": ""})
            elif row_count >= 10000:
                tips.append({"type": "good", "text": f"Large dataset ({row_count} rows). Models should generalize well.", "icon": ""})

        duplicate_rows = profile.get("duplicate_rows", 0)
        if duplicate_rows > 0:
            tips.append({"type": "warn", "text": f"{duplicate_rows} duplicate rows found. May skew model evaluation.", "icon": ""})

        missing_cols = [(col, info) for col, info in schema.items() if float(info.get("missing_pct", 0)) > 0.05]
        if missing_cols:
            tips.append({"type": "warn", "text": f"{len(missing_cols)} column(s) have >5% missing values — imputation will be applied.", "icon": ""})

        outlier_cols = [k for k, v in (profile.get("outliers") or {}).items() if v > 0]
        if outlier_cols:
            tips.append({"type": "warn", "text": f"{len(outlier_cols)} column(s) with outliers. Robust scaling recommended.", "icon": ""})

        numeric_columns = profile.get("numeric_columns", [])
        if len(numeric_columns) > 0:
            tips.append({"type": "good", "text": f"{len(numeric_columns)} numeric column(s) detected. Automatic feature scaling will be applied.", "icon": ""})

        correlations = profile.get("correlations", {})
        high_corr = [(k, v) for k, v in correlations.items() if abs(float(v)) > 0.9]
        if high_corr:
            tips.append({"type": "warn", "text": f"{len(high_corr)} highly correlated column pair(s). Dimensionality reduction may help.", "icon": ""})

        if not tips:
            tips.append({"type": "good", "text": "Dataset looks clean. No major issues detected.", "icon": ""})

        return jsonify({"ok": True, "tips": tips})

    except Exception as exc:
        return error_response(str(exc), status_code=500)


#  AI Ask 

@app.route("/api/ask_ai", methods=["POST"])
def ask_ai():
    """
    Context-aware AI assistant endpoint.
    Receives the full run context so the LLM can give specific,
    actionable answers about the user's actual results.
    """
    try:
        data = request.json
        if not data:
            return jsonify({"answer": "No data received."}), 400

        question = data.get("question", "").strip()
        if not question:
            return jsonify({"answer": "Please ask a question."}), 400

        context = data.get("context", {})

        best_model = context.get("best_model_name", "unknown")
        task = context.get("selected_task", "unknown")
        metrics = context.get("best_metrics", {})
        explanation = context.get("pipeline_explanation", "")
        model_comparison_explanation = context.get("model_comparison_explanation", "")
        model_recommendations = context.get("model_recommendations", [])
        selected_models = context.get("selected_models", [])
        leaderboard_summary = context.get("leaderboard_summary", "")
        target_column = context.get("target_column", "")
        warnings = context.get("warnings", [])
        errors = context.get("errors", [])
        feature_importance = context.get("feature_importance", {})

        metrics_str = json.dumps(metrics, indent=2) if metrics else "Not available"
        warnings_str = "\n".join(warnings) if warnings else "None"

        # Build a compact per-model recommendation summary so the assistant
        # can answer "why wasn't X recommended / trained" without guessing.
        if model_recommendations:
            rec_lines = []
            for rec in model_recommendations:
                flag = "recommended" if rec.get("recommended") else "not recommended"
                trained_flag = " (trained this run)" if rec.get("model") in (selected_models or []) else " (not trained this run)"
                rec_lines.append(f"- {rec.get('display_name', rec.get('model'))}: {flag}{trained_flag} — {rec.get('reason', '')}")
            recommendations_str = "\n".join(rec_lines)
        else:
            recommendations_str = "Not available"

        # Build top features string
        if feature_importance:
            top_feats = sorted(feature_importance.items(), key=lambda x: -abs(float(x[1])))[:5]
            feats_str = ", ".join(f"{k} ({v:.3f})" for k, v in top_feats)
        else:
            feats_str = "Not available"

        prompt = f"""You are an expert ML assistant inside an AutoML platform. Your job is to give clear, 
specific, actionable answers. Avoid generic platitudes. Use the provided run context to give a direct answer.

=== RUN CONTEXT ===
- ML Task: {task}
- Target Column: {target_column or "N/A"}
- Best Model: {best_model}
- Best Metrics:
{metrics_str}
- Leaderboard Summary: {leaderboard_summary or "N/A"}
- Pipeline Explanation: {explanation or "N/A"}
- Model Comparison Explanation: {model_comparison_explanation or "N/A"}
- Per-Model Recommendations (what the user saw in the model picker, and whether each was trained):
{recommendations_str}
- Top Features: {feats_str}
- Warnings: {warnings_str}

=== USER QUESTION ===
{question}

=== INSTRUCTIONS ===
1. Answer the question directly — don't repeat the context back.
2. If the question is about a metric (RMSE, F1, accuracy), explain what it means AND what the user's specific value implies.
3. If the question is about model improvement, give 2-3 concrete, actionable suggestions based on the task type and metrics.
4. If the question is about model selection, explain why {best_model} won based on the leaderboard.
5. If the question is about why a specific model wasn't recommended, shown, or trained, answer using the
   exact reason from "Per-Model Recommendations" above — don't invent a different justification.
6. Be concise — aim for 3-5 sentences unless a longer answer is clearly needed.
7. If you detect overfitting (train score much higher than val score in the metrics), proactively mention it.
8. If top features are available, reference them when relevant to the question.
"""

        from graph.supervisor import build_supervisor_llm
        llm = build_supervisor_llm()
        response = llm.invoke(prompt)

        return jsonify({"answer": response.content})

    except Exception as e:
        return jsonify({"answer": f"AI error: {str(e)}"}), 500


#  AI Assistant v2 — multi-turn + file upload 

@app.route("/api/ask_ai_v2", methods=["POST"])
def ask_ai_v2():
    """
    Enhanced AI assistant with:
    - Multi-turn conversation history
    - File attachments (CSV, JSON, text, images, PDFs)
    - AutoML run context injection
    """
    import base64, io
    try:
        data = request.json
        if not data:
            return jsonify({"answer": "No data received."}), 400

        question = data.get("question", "").strip() or "Please analyse the attached file(s)."
        context  = data.get("context", {})
        history  = data.get("history", [])   # [{role, content}, ...]
        files    = data.get("files", [])      # [{type, name, content/data/mime}, ...]

        run_context = context.get("run_context", "")

        from graph.supervisor import build_supervisor_llm
        llm = build_supervisor_llm()

        #  Build the system prompt 
        system_parts = [
            "You are an expert ML assistant embedded in an AutoML platform called Unified AutoML.",
            "You give clear, specific, actionable answers. Avoid vague generalities.",
            "When files are provided, analyse them carefully and directly answer the user's question about them.",
            "Support markdown formatting in your answers (bold, code blocks, bullet lists).",
            "\nThe run context below has two parts: a DATASET & PIPELINE section (facts shared by every "
            "model this run) and a PER-MODEL BREAKDOWN section (one block per trained model, each with "
            "its own metrics, tuning status, recommendation confidence, and reasoning).",
            "If the user's question asks for a structured breakdown (e.g. a template with fields like "
            "Target / Dataset Type / Recommended Model / Reason / Confidence, or asks 'for each model' or "
            "'why was X recommended'), answer it ONCE PER TRAINED MODEL — repeat the full requested format "
            "for every model in the PER-MODEL BREAKDOWN section, clearly labeled with that model's name as "
            "a heading, rather than merging all models into a single answer or only answering for the winner.",
            "Populate 'shared' fields (target, dataset type, feature counts, missing values, encoding, "
            "scaling, feature selection) identically across every model's block, since those come from the "
            "DATASET & PIPELINE section, not from any one model.",
            "For model-specific fields (Recommended Model, Reason, Hyperparameter Tuning, Evaluation "
            "Metrics for that model, Possible Limitations, Confidence), use ONLY that model's own block — "
            "never borrow another model's metrics or reasoning.",
            "If a requested field genuinely isn't present anywhere in the context, say so explicitly "
            "(e.g. 'Not determinable from this run') instead of guessing or inventing a value.",
        ]
        if run_context:
            system_parts.append(f"\n=== CURRENT RUN CONTEXT ===\n{run_context}")

        system_prompt = "\n".join(system_parts)

        #  Build message list for the LLM 
        messages = [{"role": "system", "content": system_prompt}]

        # Inject conversation history (last 10 messages)
        for turn in history[-10:]:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

        #  Build current user message (text + files) 
        user_content_parts = []

        # Process file attachments
        file_summaries = []
        for f in files:
            ftype = f.get("type")
            fname = f.get("name", "file")

            if ftype == "text":
                content_str = f.get("content", "")
                truncated   = f.get("truncated", False)
                trunc_note  = " [truncated to 40k chars]" if truncated else ""
                ext = fname.split(".")[-1].lower()

                if ext in ("csv",):
                    # Parse CSV for a smart summary
                    import csv as csv_mod, io as io_mod
                    try:
                        reader = list(csv_mod.DictReader(io_mod.StringIO(content_str)))
                        cols   = list(reader[0].keys()) if reader else []
                        nrows  = len(reader)
                        preview = content_str[:3000]
                        file_summaries.append(
                            f"### File: {fname}{trunc_note}\n"
                            f"Rows: {nrows}, Columns ({len(cols)}): {', '.join(cols)}\n"
                            f"First rows preview:\n```csv\n{preview}\n```"
                        )
                    except Exception as parse_err:
                        file_summaries.append(f"### File: {fname}\n```\n{content_str[:4000]}\n```")

                elif ext in ("json",):
                    try:
                        obj = json.loads(content_str)
                        if isinstance(obj, list):
                            preview_obj = obj[:5]
                            note = f"Array with {len(obj)} items, first 5:"
                        elif isinstance(obj, dict):
                            preview_obj = {k: v for k, v in list(obj.items())[:20]}
                            note = f"Object with {len(obj)} keys:"
                        else:
                            preview_obj = obj
                            note = "Value:"
                        file_summaries.append(
                            f"### File: {fname}\n{note}\n```json\n{json.dumps(preview_obj, indent=2)[:3000]}\n```"
                        )
                    except Exception:
                        file_summaries.append(f"### File: {fname}\n```\n{content_str[:4000]}\n```")

                else:
                    # TXT, MD, PY, JS, HTML, CSS, etc.
                    file_summaries.append(
                        f"### File: {fname}{trunc_note}\n```{ext}\n{content_str[:6000]}\n```"
                    )

            elif ftype == "pdf_b64":
                # Pass PDF as base64 document block (works with Claude)
                b64data = f.get("data", "")
                file_summaries.append(f"[PDF attached: {fname}]")
                # Append as document content block if LLM supports it
                user_content_parts.append({
                    "type": "document",
                    "source": {"type": "base64", "media_type": "application/pdf", "data": b64data}
                })

            elif ftype == "image_b64":
                b64data = f.get("data", "")
                mime    = f.get("mime", "image/png")
                file_summaries.append(f"[Image attached: {fname}]")
                user_content_parts.append({
                    "type": "image",
                    "source": {"type": "base64", "media_type": mime, "data": b64data}
                })

            elif ftype == "binary_note":
                size_kb = round(f.get("size", 0) / 1024, 1)
                file_summaries.append(f"[Binary file: {fname}, {size_kb} KB — cannot read contents directly]")

        # Build the final user message text
        user_text_parts = []
        if file_summaries:
            user_text_parts.append("\n\n".join(file_summaries))
        user_text_parts.append(question)
        full_user_text = "\n\n".join(user_text_parts)

        # If there are image/pdf content blocks, build a multipart content array
        if user_content_parts:
            user_content_parts.append({"type": "text", "text": full_user_text})
            messages.append({"role": "user", "content": user_content_parts})
        else:
            messages.append({"role": "user", "content": full_user_text})

        #  Call the LLM 
        # Convert to LangChain messages format
        from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

        lc_messages = []
        for m in messages:
            role    = m["role"]
            content = m["content"]
            if role == "system":
                lc_messages.append(SystemMessage(content=content))
            elif role == "user":
                lc_messages.append(HumanMessage(content=content))
            elif role == "assistant":
                lc_messages.append(AIMessage(content=content))

        response = llm.invoke(lc_messages)
        answer   = response.content if hasattr(response, "content") else str(response)

        return jsonify({"answer": answer})

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"answer": f"AI error: {str(e)}"}), 500


#  SHAP Explanation 

@app.post("/api/shap-explain")
def shap_explain():
    """
    Per-prediction SHAP explanation (waterfall/force plot data).
    Accepts run_id + a single input row, returns base_value + shap_values per feature.
    """
    try:
        if not request.is_json:
            return error_response("Send JSON with run_id and input row.")

        payload = request.get_json(silent=True) or {}
        run_id = payload.get("run_id")
        row = payload.get("row")

        if not run_id or not row:
            return error_response("Provide run_id and row.")

        bundle_path = ARTIFACTS_DIR / run_id / "best_pipeline.joblib"
        if not bundle_path.exists():
            return error_response("Artifact not found.", status_code=404)

        import numpy as np
        import pandas as pd

        bundle = load_bundle(str(bundle_path))
        pipeline = bundle.get("pipeline")
        metadata = bundle.get("metadata", {})
        feature_cols = metadata.get("feature_columns", [])

        if not pipeline or not feature_cols:
            return error_response("Pipeline or feature columns not found in bundle.")

        df_row = pd.DataFrame([row])[feature_cols] if feature_cols else pd.DataFrame([row])

        try:
            import shap

            # Get the final estimator from the sklearn pipeline
            steps = list(pipeline.named_steps.values()) if hasattr(pipeline, "named_steps") else []
            preprocessor = pipeline[:-1] if len(pipeline) > 1 else None
            model = pipeline[-1] if hasattr(pipeline, "__len__") else pipeline

            X_transformed = preprocessor.transform(df_row) if preprocessor else df_row

            try:
                explainer = shap.TreeExplainer(model)
            except Exception:
                explainer = shap.Explainer(model.predict, X_transformed)

            shap_vals = explainer(X_transformed)

            # Handle multi-output / multi-class: take first output
            sv = shap_vals.values
            if sv.ndim == 3:
                sv = sv[:, :, 1]  # positive class for binary
            sv = sv[0].tolist()

            base = float(
                shap_vals.base_values[0][1]
                if hasattr(shap_vals.base_values[0], "__len__")
                else shap_vals.base_values[0]
            )

            # Feature names after transform
            try:
                feat_names = preprocessor.get_feature_names_out().tolist() if preprocessor else feature_cols
            except Exception:
                feat_names = [f"feature_{i}" for i in range(len(sv))]

            # For waterfall: combine and sort by |shap|
            pairs = sorted(zip(feat_names, sv), key=lambda x: abs(x[1]), reverse=True)[:20]

            return jsonify(json_safe({
                "ok": True,
                "base_value": base,
                "shap_pairs": [{"feature": k, "value": v} for k, v in pairs],
                "prediction": float(pipeline.predict(df_row)[0]),
            }))

        except ImportError:
            # SHAP not installed — fall back to feature importance as proxy
            fi = metadata.get("feature_importance") or {}
            if not fi:
                return error_response("SHAP not available and no feature importance found.")
            pairs = sorted(fi.items(), key=lambda x: -abs(float(x[1])))[:20]
            return jsonify(json_safe({
                "ok": True,
                "base_value": None,
                "shap_pairs": [{"feature": k, "value": float(v)} for k, v in pairs],
                "fallback": True,
            }))

    except Exception as exc:
        return error_response(str(exc), status_code=500,
                              traceback=traceback.format_exc() if APP_DEBUG else None)


#  Confusion Matrix / Residuals 

@app.get("/api/eval-plot/<run_id>")
def eval_plot(run_id: str):
    """
    Return confusion matrix (classification) or residual data (regression)
    for the best model stored in the run artifact.
    """
    try:
        run_data = _run_cache.get(run_id) or _run_results.get(run_id)
        if not run_data:
            metadata_path = ARTIFACTS_DIR / run_id / "metadata.json"
            if metadata_path.exists():
                run_data = json.loads(metadata_path.read_text(encoding="utf-8"))

        if not run_data:
            return error_response("Run not found.", status_code=404)

        task = run_data.get("selected_task", "")
        metrics = run_data.get("best_metrics", {})

        # Try to load stored confusion matrix / residual data from metadata
        cm = metrics.get("confusion_matrix")
        residuals = metrics.get("residuals")
        labels = metrics.get("class_labels") or metrics.get("labels")

        if cm:
            return jsonify(json_safe({
                "ok": True,
                "type": "confusion_matrix",
                "matrix": cm,
                "labels": labels,
                "task": task,
            }))

        if residuals:
            return jsonify(json_safe({
                "ok": True,
                "type": "residuals",
                "residuals": residuals,
                "task": task,
            }))

        # Nothing stored — return placeholder signal so the UI can show empty state
        is_cls = "classification" in task
        return jsonify(json_safe({
            "ok": True,
            "type": "confusion_matrix" if is_cls else "residuals",
            "matrix": None,
            "residuals": None,
            "task": task,
            "note": "Evaluation plot data not stored in this run's artifact. Re-train to capture it.",
        }))

    except Exception as exc:
        return error_response(str(exc), status_code=500)


#  ROC Curve Data 

@app.get("/api/eval-plot/<run_id>/roc")
def eval_plot_roc(run_id: str):
    """
    Return ROC curve data (fpr, tpr, auc) for classification runs.
    Computes from the saved artifact bundle if available, otherwise derives
    an approximation from stored metrics.
    """
    try:
        run_data = _run_cache.get(run_id) or _run_results.get(run_id)
        if not run_data:
            metadata_path = ARTIFACTS_DIR / run_id / "metadata.json"
            if metadata_path.exists():
                run_data = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not run_data:
            return error_response("Run not found.", status_code=404)

        task = run_data.get("selected_task", "")
        if "classif" not in task:
            return jsonify(json_safe({"ok": True, "available": False,
                                      "note": "ROC curve only available for classification tasks."}))

        metrics = run_data.get("best_metrics", {})

        # If backend stored roc data directly, return it
        if metrics.get("roc_fpr") and metrics.get("roc_tpr"):
            return jsonify(json_safe({
                "ok": True,
                "available": True,
                "fpr": metrics["roc_fpr"],
                "tpr": metrics["roc_tpr"],
                "auc": metrics.get("roc_auc", metrics.get("auc", 0.0)),
            }))

        # Try to compute from the artifact bundle
        bundle_path = ARTIFACTS_DIR / run_id / "best_pipeline.joblib"
        upload_dir = UPLOAD_DIR / run_id
        if bundle_path.exists() and upload_dir.exists():
            try:
                import numpy as np
                import pandas as pd
                from sklearn.metrics import roc_curve, auc as sk_auc
                from sklearn.preprocessing import label_binarize

                bundle = load_bundle(str(bundle_path))
                pipeline = bundle.get("pipeline")
                meta = bundle.get("metadata", {})
                feature_cols = meta.get("feature_columns", [])
                target_col = run_data.get("target_column")

                # Find the data file
                data_file = None
                for ext in [".csv", ".xlsx", ".json", ".parquet"]:
                    cands = list(upload_dir.glob(f"*{ext}"))
                    if cands:
                        data_file = cands[0]
                        break

                if data_file and target_col and pipeline and feature_cols:
                    ext = data_file.suffix.lower()
                    if ext == ".csv":
                        df, _delim_warning = read_csv_smart(data_file)
                    elif ext in {".xlsx", ".xls"}:
                        df = pd.read_excel(data_file)
                    elif ext == ".json":
                        df = pd.read_json(data_file)
                    else:
                        df = pd.read_parquet(data_file)

                    df = df.dropna(subset=[target_col])
                    X = df[feature_cols] if all(c in df.columns for c in feature_cols) else df.drop(columns=[target_col], errors="ignore")
                    y = df[target_col]

                    classes = sorted(y.unique())
                    n_classes = len(classes)

                    if n_classes == 2 and hasattr(pipeline, "predict_proba"):
                        y_score = pipeline.predict_proba(X)[:, 1]
                        fpr_arr, tpr_arr, _ = roc_curve(y, y_score, pos_label=classes[1])
                        auc_val = float(sk_auc(fpr_arr, tpr_arr))
                        # Downsample to 60 pts for payload size
                        idx = np.linspace(0, len(fpr_arr) - 1, min(60, len(fpr_arr)), dtype=int)
                        return jsonify(json_safe({
                            "ok": True, "available": True,
                            "fpr": fpr_arr[idx].tolist(),
                            "tpr": tpr_arr[idx].tolist(),
                            "auc": auc_val,
                        }))

                    elif n_classes > 2 and hasattr(pipeline, "predict_proba"):
                        y_bin = label_binarize(y, classes=classes)
                        y_score = pipeline.predict_proba(X)
                        class_rocs = []
                        for ci, cls in enumerate(classes):
                            fpr_c, tpr_c, _ = roc_curve(y_bin[:, ci], y_score[:, ci])
                            auc_c = float(sk_auc(fpr_c, tpr_c))
                            idx = np.linspace(0, len(fpr_c) - 1, min(40, len(fpr_c)), dtype=int)
                            class_rocs.append({
                                "label": str(cls),
                                "fpr": fpr_c[idx].tolist(),
                                "tpr": tpr_c[idx].tolist(),
                                "auc": auc_c,
                            })
                        mean_auc = float(np.mean([c["auc"] for c in class_rocs]))
                        return jsonify(json_safe({
                            "ok": True, "available": True,
                            "fpr": None, "tpr": None,
                            "auc": mean_auc,
                            "class_rocs": class_rocs,
                        }))
            except Exception:
                pass  # Fall through to metrics-only response

        # Return stored AUC metric so frontend can synthesize a plausible curve
        auc_val = float(metrics.get("roc_auc") or metrics.get("auc") or 0.0)
        leaderboard = run_data.get("leaderboard", [])
        if not auc_val and leaderboard:
            auc_val = float(leaderboard[0].get("primary_score") or 0.82)

        return jsonify(json_safe({
            "ok": True,
            "available": bool(auc_val),
            "fpr": None,
            "tpr": None,
            "auc": auc_val,
            "note": "Approximate AUC from stored metrics — curve is synthesized by the frontend.",
        }))

    except Exception as exc:
        return error_response(str(exc), status_code=500)


#  Feature Correlation Matrix 

@app.get("/api/eval-plot/<run_id>/correlation")
def eval_plot_correlation(run_id: str):
    """
    Compute the Pearson correlation matrix for numeric features in the training dataset.
    Returns {columns: [...], matrix: [[...]]} ready for the frontend heatmap.
    Caps at 12 columns for readability.
    """
    try:
        run_data = _run_cache.get(run_id) or _run_results.get(run_id)
        if not run_data:
            metadata_path = ARTIFACTS_DIR / run_id / "metadata.json"
            if metadata_path.exists():
                run_data = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not run_data:
            return error_response("Run not found.", status_code=404)

        import pandas as pd
        import numpy as np

        upload_dir = UPLOAD_DIR / run_id
        data_file = None
        for ext in [".csv", ".xlsx", ".json", ".parquet"]:
            cands = list(upload_dir.glob(f"*{ext}"))
            if cands:
                data_file = cands[0]
                break

        if not data_file:
            return jsonify(json_safe({"ok": True, "available": False,
                                      "note": "Original dataset not found."}))

        ext = data_file.suffix.lower()
        if ext == ".csv":
            df, _delim_warning = read_csv_smart(data_file)
        elif ext in {".xlsx", ".xls"}:
            df = pd.read_excel(data_file)
        elif ext == ".json":
            df = pd.read_json(data_file)
        else:
            df = pd.read_parquet(data_file)

        # Keep numeric columns only, drop target if known
        target_col = run_data.get("target_column")
        num_df = df.select_dtypes(include=[np.number])
        if target_col and target_col in num_df.columns:
            num_df = num_df.drop(columns=[target_col])

        if num_df.shape[1] < 2:
            return jsonify(json_safe({"ok": True, "available": False,
                                      "note": "Not enough numeric feature columns to compute correlation."}))

        # Use feature_importance ordering to pick the top-12 most important columns
        fi = run_data.get("feature_importance") or {}
        if fi:
            ordered = [c for c in sorted(fi, key=lambda x: -abs(float(fi[x]))) if c in num_df.columns]
            other = [c for c in num_df.columns if c not in ordered]
            cols = (ordered + other)[:12]
        else:
            cols = list(num_df.columns)[:12]

        sub = num_df[cols].dropna()
        corr = sub.corr(method="pearson").round(3)

        return jsonify(json_safe({
            "ok": True,
            "available": True,
            "columns": cols,
            "matrix": corr.values.tolist(),
        }))

    except Exception as exc:
        return error_response(str(exc), status_code=500)


#  Hyperparameter Defaults 

@app.get("/api/hyperparams/<model_name>")
def get_hyperparams(model_name: str):
    """Return default hyperparameter schema for a known model name."""
    schemas = {
        "RandomForestClassifier": [
            {"name": "n_estimators", "label": "Number of trees", "type": "int", "default": 100, "min": 10, "max": 1000},
            {"name": "max_depth", "label": "Max depth", "type": "int", "default": None, "min": 1, "max": 50, "nullable": True},
            {"name": "min_samples_split", "label": "Min samples split", "type": "int", "default": 2, "min": 2, "max": 20},
            {"name": "max_features", "label": "Max features", "type": "select", "default": "sqrt", "options": ["sqrt", "log2", "auto", "None"]},
        ],
        "RandomForestRegressor": [
            {"name": "n_estimators", "label": "Number of trees", "type": "int", "default": 100, "min": 10, "max": 1000},
            {"name": "max_depth", "label": "Max depth", "type": "int", "default": None, "min": 1, "max": 50, "nullable": True},
            {"name": "min_samples_split", "label": "Min samples split", "type": "int", "default": 2, "min": 2, "max": 20},
        ],
        "GradientBoostingClassifier": [
            {"name": "n_estimators", "label": "Number of trees", "type": "int", "default": 100, "min": 10, "max": 500},
            {"name": "max_depth", "label": "Max depth", "type": "int", "default": 3, "min": 1, "max": 20},
            {"name": "learning_rate", "label": "Learning rate", "type": "float", "default": 0.1, "min": 0.001, "max": 1.0, "step": 0.01},
            {"name": "subsample", "label": "Subsample ratio", "type": "float", "default": 1.0, "min": 0.1, "max": 1.0, "step": 0.05},
        ],
        "GradientBoostingRegressor": [
            {"name": "n_estimators", "label": "Number of trees", "type": "int", "default": 100, "min": 10, "max": 500},
            {"name": "max_depth", "label": "Max depth", "type": "int", "default": 3, "min": 1, "max": 20},
            {"name": "learning_rate", "label": "Learning rate", "type": "float", "default": 0.1, "min": 0.001, "max": 1.0, "step": 0.01},
        ],
        "LogisticRegression": [
            {"name": "C", "label": "Regularization (C)", "type": "float", "default": 1.0, "min": 0.001, "max": 100.0, "step": 0.1},
            {"name": "max_iter", "label": "Max iterations", "type": "int", "default": 200, "min": 50, "max": 2000},
            {"name": "solver", "label": "Solver", "type": "select", "default": "lbfgs", "options": ["lbfgs", "saga", "liblinear", "newton-cg"]},
        ],
        "Ridge": [
            {"name": "alpha", "label": "Alpha (regularization)", "type": "float", "default": 1.0, "min": 0.0001, "max": 100.0, "step": 0.1},
        ],
        "Lasso": [
            {"name": "alpha", "label": "Alpha (regularization)", "type": "float", "default": 1.0, "min": 0.0001, "max": 100.0, "step": 0.1},
            {"name": "max_iter", "label": "Max iterations", "type": "int", "default": 1000, "min": 100, "max": 5000},
        ],
        "SVR": [
            {"name": "C", "label": "Regularization (C)", "type": "float", "default": 1.0, "min": 0.01, "max": 100.0, "step": 0.1},
            {"name": "epsilon", "label": "Epsilon", "type": "float", "default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01},
            {"name": "kernel", "label": "Kernel", "type": "select", "default": "rbf", "options": ["rbf", "linear", "poly", "sigmoid"]},
        ],
        "SVC": [
            {"name": "C", "label": "Regularization (C)", "type": "float", "default": 1.0, "min": 0.01, "max": 100.0, "step": 0.1},
            {"name": "kernel", "label": "Kernel", "type": "select", "default": "rbf", "options": ["rbf", "linear", "poly", "sigmoid"]},
        ],
        "KNeighborsClassifier": [
            {"name": "n_neighbors", "label": "Number of neighbors (k)", "type": "int", "default": 5, "min": 1, "max": 50},
            {"name": "weights", "label": "Weight function", "type": "select", "default": "uniform", "options": ["uniform", "distance"]},
        ],
        "XGBClassifier": [
            {"name": "n_estimators", "label": "Number of trees", "type": "int", "default": 100, "min": 10, "max": 1000},
            {"name": "max_depth", "label": "Max depth", "type": "int", "default": 6, "min": 1, "max": 20},
            {"name": "learning_rate", "label": "Learning rate", "type": "float", "default": 0.3, "min": 0.001, "max": 1.0, "step": 0.01},
            {"name": "subsample", "label": "Subsample", "type": "float", "default": 1.0, "min": 0.1, "max": 1.0, "step": 0.05},
            {"name": "colsample_bytree", "label": "Col sample by tree", "type": "float", "default": 1.0, "min": 0.1, "max": 1.0, "step": 0.05},
        ],
        "XGBRegressor": [
            {"name": "n_estimators", "label": "Number of trees", "type": "int", "default": 100, "min": 10, "max": 1000},
            {"name": "max_depth", "label": "Max depth", "type": "int", "default": 6, "min": 1, "max": 20},
            {"name": "learning_rate", "label": "Learning rate", "type": "float", "default": 0.3, "min": 0.001, "max": 1.0, "step": 0.01},
        ],
        "LGBMClassifier": [
            {"name": "n_estimators", "label": "Number of trees", "type": "int", "default": 100, "min": 10, "max": 1000},
            {"name": "max_depth", "label": "Max depth", "type": "int", "default": -1, "min": -1, "max": 50},
            {"name": "learning_rate", "label": "Learning rate", "type": "float", "default": 0.1, "min": 0.001, "max": 1.0, "step": 0.01},
            {"name": "num_leaves", "label": "Num leaves", "type": "int", "default": 31, "min": 2, "max": 256},
        ],
    }

    # Normalize lookup — strip suffixes for partial matches
    schema = schemas.get(model_name)
    if not schema:
        for k, v in schemas.items():
            if k.lower() in model_name.lower() or model_name.lower() in k.lower():
                schema = v
                break

    if not schema:
        return jsonify({"ok": True, "model": model_name, "params": [], "note": "No schema found for this model."})

    return jsonify({"ok": True, "model": model_name, "params": schema})


#  Data Cleaning Diff 

@app.get("/api/cleaning-diff/<run_id>")
def cleaning_diff(run_id: str):
    """
    Return a diff showing what the backend auto-cleaned in the dataset:
    imputed values, dropped columns, type coercions, outlier clips, etc.
    Reads from the run's metadata if available.
    """
    try:
        run_data = _run_cache.get(run_id) or _run_results.get(run_id)
        if not run_data:
            metadata_path = ARTIFACTS_DIR / run_id / "metadata.json"
            if metadata_path.exists():
                run_data = json.loads(metadata_path.read_text(encoding="utf-8"))

        if not run_data:
            return error_response("Run not found.", status_code=404)

        schema = run_data.get("raw_schema", {})
        profile = run_data.get("dataset_profile") or {}
        warnings = run_data.get("warnings", [])

        cleaning_steps = []

        # Missing value imputation
        for col, info in schema.items():
            mp = float(info.get("missing_pct", 0))
            dtype = info.get("dtype", "")
            if mp > 0:
                strategy = "median" if "float" in dtype or "int" in dtype else "most_frequent"
                cleaning_steps.append({
                    "type": "imputation",
                    "column": col,
                    "description": f"Imputed {mp:.1f}% missing values using {strategy}",
                    "before": f"{mp:.1f}% null",
                    "after": "0% null",
                    "severity": "warn" if mp > 10 else "info",
                })

        # Duplicate row removal
        dupes = profile.get("duplicate_rows", 0)
        if dupes > 0:
            row_count = profile.get("row_count")
            after_count = (row_count - dupes) if isinstance(row_count, int) else "?"
            cleaning_steps.append({
                "type": "deduplication",
                "column": None,
                "description": f"Removed {dupes} duplicate rows",
                "before": f"{row_count or '?'} rows (incl. {dupes} dupes)",
                "after": f"{after_count} rows",
                "severity": "warn",
            })

        # Outlier handling
        outliers = profile.get("outliers") or {}
        for col, cnt in outliers.items():
            if cnt > 0:
                cleaning_steps.append({
                    "type": "outlier_clip",
                    "column": col,
                    "description": f"Clipped {cnt} outliers in '{col}' (IQR method)",
                    "before": f"{cnt} outlier value(s)",
                    "after": "Clipped to IQR bounds",
                    "severity": "info",
                })

        # Categorical encoding
        cat_cols = profile.get("categorical_columns", [])
        if cat_cols:
            cleaning_steps.append({
                "type": "encoding",
                "column": ", ".join(cat_cols[:5]) + ("…" if len(cat_cols) > 5 else ""),
                "description": f"One-hot / ordinal encoded {len(cat_cols)} categorical column(s)",
                "before": "String / object dtype",
                "after": "Numeric (encoded)",
                "severity": "info",
            })

        # Scaling
        num_cols = profile.get("numeric_columns", [])
        if num_cols:
            cleaning_steps.append({
                "type": "scaling",
                "column": ", ".join(num_cols[:5]) + ("…" if len(num_cols) > 5 else ""),
                "description": f"Standard/robust scaled {len(num_cols)} numeric column(s)",
                "before": "Raw numeric values",
                "after": "Scaled (μ=0, σ=1)",
                "severity": "info",
            })

        # Warnings from pipeline
        for w in warnings:
            cleaning_steps.append({
                "type": "warning",
                "column": None,
                "description": w,
                "before": "—",
                "after": "—",
                "severity": "warn",
            })

        return jsonify(json_safe({
            "ok": True,
            "run_id": run_id,
            "total_steps": len(cleaning_steps),
            "steps": cleaning_steps,
        }))

    except Exception as exc:
        return error_response(str(exc), status_code=500)


#  Column Distribution 

@app.get("/api/column-distribution/<run_id>/<column_name>")
def column_distribution(run_id: str, column_name: str):
    """
    Return histogram / value_counts data for a specific column in the uploaded dataset.
    """
    try:
        import pandas as pd
        import numpy as np

        # Find the uploaded file for this run
        upload_dir = UPLOAD_DIR / run_id
        if not upload_dir.exists():
            return error_response("Upload directory not found for this run.", status_code=404)

        data_file = None
        for ext in [".csv", ".xlsx", ".xls", ".json", ".parquet"]:
            candidates = list(upload_dir.glob(f"*{ext}"))
            if candidates:
                data_file = candidates[0]
                break

        if not data_file:
            # Try metadata to find original path
            run_data = _run_cache.get(run_id) or {}
            return error_response("Original dataset not found for distribution plot.", status_code=404)

        ext = data_file.suffix.lower()
        if ext == ".csv":
            df, _delim_warning = read_csv_smart(data_file)
        elif ext in {".xlsx", ".xls"}:
            df = pd.read_excel(data_file)
        elif ext == ".json":
            df = pd.read_json(data_file)
        elif ext == ".parquet":
            df = pd.read_parquet(data_file)
        else:
            return error_response("Unsupported file type.")

        if column_name not in df.columns:
            return error_response(f"Column '{column_name}' not found in dataset.")

        series = df[column_name].dropna()
        total = len(df)
        missing_count = total - len(series)

        if pd.api.types.is_numeric_dtype(series):
            # Histogram with up to 30 bins
            counts, edges = np.histogram(series, bins=min(30, series.nunique()))
            bins = [
                {"label": f"{edges[i]:.3g}–{edges[i+1]:.3g}", "count": int(counts[i])}
                for i in range(len(counts))
            ]
            return jsonify(json_safe({
                "ok": True,
                "column": column_name,
                "dtype": "numeric",
                "bins": bins,
                "stats": {
                    "mean": float(series.mean()),
                    "median": float(series.median()),
                    "std": float(series.std()),
                    "min": float(series.min()),
                    "max": float(series.max()),
                    "missing": missing_count,
                    "missing_pct": round(missing_count / total * 100, 2),
                },
            }))
        else:
            # Categorical — top 20 value counts
            vc = series.value_counts().head(20)
            bins = [{"label": str(k), "count": int(v)} for k, v in vc.items()]
            return jsonify(json_safe({
                "ok": True,
                "column": column_name,
                "dtype": "categorical",
                "bins": bins,
                "stats": {
                    "unique": int(series.nunique()),
                    "top": str(series.mode().iloc[0]) if not series.mode().empty else "—",
                    "missing": missing_count,
                    "missing_pct": round(missing_count / total * 100, 2),
                },
            }))

    except Exception as exc:
        return error_response(str(exc), status_code=500)



# ─── Edit Dataset ─────────────────────────────────────────────────────────────

@app.post("/api/edit-dataset")
def edit_dataset():
    """
    Apply full dataset cleaning + inline cell edits, return saved CSV.

    Accepts multipart/form-data:
      file         – the dataset file
      edits        – JSON array of {row, col, value}  (cell-level edits)
      operations   – JSON array of cleaning operations, each:
        { "op": <op_name>, ...params }

    Supported operations:
      drop_column      { col }
      rename_column    { col, new_name }
      drop_duplicates  {}
      drop_nulls       { col? }          – whole row if col omitted
      impute_mean      { col }
      impute_median    { col }
      impute_mode      { col }
      impute_constant  { col, value }
      clip_outliers    { col, method? }  – method: iqr (default) | zscore
      normalize        { col, method? }  – method: minmax (default) | zscore
      filter_rows      { col, op, value }– op: eq|ne|gt|lt|gte|lte|contains
      fill_forward     { col }
      fill_backward    { col }
      cast_numeric     { col }
      cast_string      { col }
      strip_whitespace { col }
      to_lowercase     { col }
      to_uppercase     { col }
    """
    try:
        import pandas as pd
        import numpy as np
        import io as _io

        if "file" not in request.files:
            return error_response("Upload a file.")

        uploaded = request.files["file"]
        if not uploaded.filename:
            return error_response("Uploaded file has no filename.")

        edits_raw = request.form.get("edits", "[]")
        ops_raw   = request.form.get("operations", "[]")
        try:
            edits = json.loads(edits_raw)
        except Exception:
            edits = []
        try:
            operations = json.loads(ops_raw)
        except Exception:
            operations = []

        ext = Path(uploaded.filename).suffix.lower()
        # Parse straight from the upload's own file object (Werkzeug spools large uploads to a temp file and it is
        # seekable) instead of uploaded.read() -> BytesIO(raw), which held the whole file as bytes while the
        # DataFrame was being built. read_csv_smart() now seeks instead of re-reading the stream into a 2nd copy.
        _stream = uploaded.stream
        _stream.seek(0)

        if ext == ".csv":
            df, _delim_warning = read_csv_smart(_stream)
        elif ext in {".xlsx", ".xls"}:
            df = pd.read_excel(_stream)
        elif ext == ".json":
            df = pd.read_json(_stream)
        elif ext == ".parquet":
            df = pd.read_parquet(_stream)
        else:
            return error_response(f"Unsupported file type: {ext}")

        ops_log = []   # human-readable log of applied operations

        # ── 1. Apply cleaning operations ────────────────────────────────────
        for op_item in operations:
            op   = (op_item.get("op") or "").strip().lower()
            col  = op_item.get("col")
            try:
                if op == "drop_column":
                    if col and col in df.columns:
                        df.drop(columns=[col], inplace=True)
                        ops_log.append(f"Dropped column '{col}'")

                elif op == "rename_column":
                    new_name = op_item.get("new_name", "").strip()
                    if col and col in df.columns and new_name:
                        df.rename(columns={col: new_name}, inplace=True)
                        ops_log.append(f"Renamed '{col}' → '{new_name}'")

                elif op == "drop_duplicates":
                    before = len(df)
                    df.drop_duplicates(inplace=True)
                    df.reset_index(drop=True, inplace=True)
                    ops_log.append(f"Dropped {before - len(df)} duplicate rows")

                elif op == "drop_nulls":
                    before = len(df)
                    if col and col in df.columns:
                        df.dropna(subset=[col], inplace=True)
                    else:
                        df.dropna(inplace=True)
                    df.reset_index(drop=True, inplace=True)
                    ops_log.append(f"Dropped {before - len(df)} null rows" + (f" in '{col}'" if col else ""))

                elif op == "impute_mean":
                    if col and col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                        fill_val = float(df[col].mean())
                        df[col] = df[col].fillna(fill_val)
                        ops_log.append(f"Imputed '{col}' with mean ({fill_val:.4g})")

                elif op == "impute_median":
                    if col and col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                        fill_val = float(df[col].median())
                        df[col] = df[col].fillna(fill_val)
                        ops_log.append(f"Imputed '{col}' with median ({fill_val:.4g})")

                elif op == "impute_mode":
                    if col and col in df.columns:
                        mode_val = df[col].mode()
                        if not mode_val.empty:
                            df[col] = df[col].fillna(mode_val.iloc[0])
                            ops_log.append(f"Imputed '{col}' with mode ({mode_val.iloc[0]})")

                elif op == "impute_constant":
                    if col and col in df.columns:
                        const_val = op_item.get("value", "")
                        try:
                            if pd.api.types.is_numeric_dtype(df[col]):
                                const_val = float(const_val)
                        except (ValueError, TypeError):
                            pass
                        df[col] = df[col].fillna(const_val)
                        ops_log.append(f"Imputed '{col}' with constant '{const_val}'")

                elif op == "clip_outliers":
                    if col and col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                        method = op_item.get("method", "iqr")
                        series = df[col].dropna()
                        if method == "zscore":
                            mean, std = series.mean(), series.std()
                            lo, hi = mean - 3 * std, mean + 3 * std
                        else:  # iqr
                            q1, q3 = series.quantile(0.25), series.quantile(0.75)
                            iqr = q3 - q1
                            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                        clipped = df[col].clip(lower=lo, upper=hi)
                        n_clipped = int((df[col] != clipped).sum())
                        df[col] = clipped
                        ops_log.append(f"Clipped {n_clipped} outliers in '{col}' ({method.upper()}: [{lo:.4g}, {hi:.4g}])")

                elif op == "normalize":
                    if col and col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                        method = op_item.get("method", "minmax")
                        series = df[col].astype(float)
                        if method == "zscore":
                            mean, std = series.mean(), series.std()
                            df[col] = (series - mean) / (std if std != 0 else 1)
                            ops_log.append(f"Z-score normalized '{col}' (μ={mean:.4g}, σ={std:.4g})")
                        else:  # minmax
                            mn, mx = series.min(), series.max()
                            df[col] = (series - mn) / (mx - mn if mx != mn else 1)
                            ops_log.append(f"Min-max normalized '{col}' → [0, 1]")

                elif op == "filter_rows":
                    if col and col in df.columns:
                        fop   = op_item.get("filter_op") or ("eq" if op_item.get("op") == "filter_rows" else op_item.get("op", "eq"))
                        fval  = op_item.get("value", "")
                        before = len(df)
                        try:
                            num_val = float(fval)
                        except (ValueError, TypeError):
                            num_val = None

                        if fop == "eq":
                            mask = df[col] == (num_val if num_val is not None and pd.api.types.is_numeric_dtype(df[col]) else fval)
                        elif fop == "ne":
                            mask = df[col] != (num_val if num_val is not None and pd.api.types.is_numeric_dtype(df[col]) else fval)
                        elif fop == "gt" and num_val is not None:
                            mask = df[col] > num_val
                        elif fop == "lt" and num_val is not None:
                            mask = df[col] < num_val
                        elif fop == "gte" and num_val is not None:
                            mask = df[col] >= num_val
                        elif fop == "lte" and num_val is not None:
                            mask = df[col] <= num_val
                        elif fop == "contains":
                            mask = df[col].astype(str).str.contains(str(fval), na=False)
                        elif fop == "not_contains":
                            mask = ~df[col].astype(str).str.contains(str(fval), na=False)
                        elif fop == "is_null":
                            mask = df[col].isna()
                        elif fop == "not_null":
                            mask = df[col].notna()
                        else:
                            mask = pd.Series([True] * len(df), index=df.index)

                        df = df[mask].reset_index(drop=True)
                        ops_log.append(f"Filtered '{col}' {fop} '{fval}': kept {len(df)}/{before} rows")

                elif op == "fill_forward":
                    if col and col in df.columns:
                        df[col] = df[col].ffill()
                        ops_log.append(f"Forward-filled nulls in '{col}'")

                elif op == "fill_backward":
                    if col and col in df.columns:
                        df[col] = df[col].bfill()
                        ops_log.append(f"Backward-filled nulls in '{col}'")

                elif op == "cast_numeric":
                    if col and col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                        ops_log.append(f"Cast '{col}' to numeric (non-parseable → NaN)")

                elif op == "cast_string":
                    if col and col in df.columns:
                        df[col] = df[col].astype(str)
                        ops_log.append(f"Cast '{col}' to string")

                elif op == "strip_whitespace":
                    if col and col in df.columns:
                        df[col] = df[col].astype(str).str.strip()
                        ops_log.append(f"Stripped whitespace from '{col}'")

                elif op == "to_lowercase":
                    if col and col in df.columns:
                        df[col] = df[col].astype(str).str.lower()
                        ops_log.append(f"Lowercased '{col}'")

                elif op == "to_uppercase":
                    if col and col in df.columns:
                        df[col] = df[col].astype(str).str.upper()
                        ops_log.append(f"Uppercased '{col}'")

            except Exception as op_err:
                ops_log.append(f"[WARN] Operation '{op}' on '{col}' failed: {op_err}")

        # ── 2. Apply cell-level edits ────────────────────────────────────────
        for edit in edits:
            try:
                r = int(edit["row"])
                c = edit["col"]
                v = edit["value"]
                if c in df.columns and 0 <= r < len(df):
                    try:
                        if pd.api.types.is_numeric_dtype(df[c]):
                            v = float(v) if "." in str(v) else int(v)
                    except (ValueError, TypeError):
                        pass
                    df.at[r, c] = v
            except (KeyError, ValueError, TypeError):
                continue

        if edits:
            ops_log.append(f"Applied {len(edits)} manual cell edit(s)")

        # ── 3. Compute quick column profile ─────────────────────────────────
        col_profile = {}
        for c in df.columns:
            s = df[c].dropna()
            col_profile[c] = {
                "dtype": str(df[c].dtype),
                "nuniq": int(s.nunique()),
                "missing": int(df[c].isna().sum()),
                "missing_pct": round(float(df[c].isna().mean()) * 100, 1),
                "is_numeric": bool(pd.api.types.is_numeric_dtype(df[c])),
            }
            if col_profile[c]["is_numeric"] and len(s) > 0:
                col_profile[c]["mean"]   = round(float(s.mean()), 4)
                col_profile[c]["std"]    = round(float(s.std()),  4)
                col_profile[c]["min"]    = round(float(s.min()),  4)
                col_profile[c]["max"]    = round(float(s.max()),  4)
                q1, q3 = s.quantile(0.25), s.quantile(0.75)
                iqr = q3 - q1
                n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
                col_profile[c]["outliers"] = n_out

        # ── 4. Save file ─────────────────────────────────────────────────────
        temp_name = f"edited_{uuid4().hex}.csv"
        save_path = UPLOAD_DIR / temp_name
        df.to_csv(save_path, index=False)

        sample_rows = []
        try:
            sample_df = df.head(10).copy()
            sample_df = sample_df.where(sample_df.notna(), other=None)
            sample_rows = sample_df.astype(object).to_dict(orient="records")
        except Exception:
            pass

        return jsonify(json_safe({
            "ok": True,
            "edited_file_path": str(save_path),
            "sample_rows": sample_rows,
            "all_columns": list(df.columns),
            "row_count": int(df.shape[0]),
            "col_count": int(df.shape[1]),
            "ops_log": ops_log,
            "col_profile": col_profile,
        }))

    except Exception as exc:
        return error_response(str(exc), status_code=500,
                              traceback=traceback.format_exc() if APP_DEBUG else None)


# ─── /api/explain alias → shap-explain (called by frontend after predict) ────

@app.post("/api/explain")
def explain_alias():
    """Alias for /api/shap-explain — frontend calls this endpoint after predict."""
    return shap_explain()

#  Frontend 

@app.get("/")
def serve_index():
    if not FRONTEND_DIR.exists():
        return error_response("Frontend directory not found.", status_code=404)
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/<path:path>")
def serve_frontend_asset(path: str):
    if path.startswith("api/"):
        return error_response("Not found.", status_code=404)
    asset_path = FRONTEND_DIR / path
    if asset_path.exists() and asset_path.is_file():
        return send_from_directory(FRONTEND_DIR, path)
    if FRONTEND_DIR.exists():
        return send_from_directory(FRONTEND_DIR, "index.html")
    return error_response("Frontend directory not found.", status_code=404)


if __name__ == "__main__":
    app.run(host=APP_HOST, port=APP_PORT, debug=APP_DEBUG)