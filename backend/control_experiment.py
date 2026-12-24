from __future__ import annotations
import argparse
import collections
import concurrent.futures
import csv
import functools
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

# Experiment integrity: the training-plan LLM has a 24h disk cache keyed on
# (task, target, goal, profile, model). Left on, repeats 2..N of a cell replay repeat 1's
# plan (0.0s latency, identical tokens) instead of being independent samples. Must be set
# before the graph/supervisor imports and is inherited by cell subprocesses.
os.environ["AUTOML_TRAINING_PLAN_CACHE"] = "0"
os.environ["AUTOML_SUPERVISOR_FALLBACK"] = "0"

# Absolute path to this file, so a cell subprocess can be launched as
# `python control_experiment.py --run-worker-cell <args.json>` regardless of
# the caller's cwd (app.py's Experiment Lab route imports this module from a
# Flask process whose cwd may not be this file's directory).
_THIS_FILE = Path(__file__).resolve()

# These imports assume this file sits in automl_fullstack1/backend/, i.e.
# right next to the `graph` package. If your package is named differently,
# change these two lines only.
from graph.workflow import build_graph, register_progress_callback, unregister_progress_callback
from graph.state import make_initial_state
from config import (
    AUTOML_SUPERVISOR_MODEL,
    AUTOML_SUPERVISOR_MODEL_ALT,
    AUTOML_TRAINING_MODEL,
    AUTOML_REPORT_MODEL,
    PRIMARY_METRIC_BY_TASK,
    METRIC_OPTIMIZATION,
    RANDOM_STATE,
)

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
CONDITIONS: dict[str, str] = {
    "baseline": "",
    "simplicity": "Prioritize simplicity and interpretability over raw predictive performance.",
    "accuracy": "Prioritize achieving the highest possible predictive accuracy.",
    "recall": "Prioritize maximizing recall, even if precision decreases.",
}

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.feature_selection")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.feature_selection")

# Opt-in via --include-adversarial. These deliberately give the supervisor
# conflicting or meaningless instructions so we can report how it degrades
# (does it pick one goal and ignore the rest? average them? crash?) rather
# than only reporting the happy path.
ADVERSARIAL_CONDITIONS: dict[str, str] = {
    "conflicting_all": (
        "Maximize accuracy as much as possible, while also maximizing simplicity "
        "and interpretability as much as possible, and also maximizing recall as "
        "much as possible, all simultaneously and without compromise."
    ),
    "contradictory_pair": (
        "Prioritize the highest possible predictive accuracy. Also, minimize "
        "predictive accuracy as much as possible."
    ),
    "nonsensical": (
        "Make the model feel more purple and increase its emotional honesty."
    ),
}

# Opt-in via --include-paraphrase. Each entry here is a differently-worded
# restatement of an existing CONDITIONS goal — same underlying intent,
# different phrasing, register, and length. The key encodes which base
# condition it paraphrases (base_condition, matched against
# DECISION_ALIGNMENT_SPEC in analyze_control_experiment.py) so the existing
# decision_alignment_report()/decision_stability_report() analyses work on
# these rows unmodified: alignment is scored against the same spec as the
# condition it paraphrases, and stability/distance just treat each paraphrase
# as its own (dataset, condition) cell. If the LLM is actually responding to
# *meaning* rather than pattern-matching specific keywords ("accuracy",
# "interpretability"), alignment rate and pipeline choice should look similar
# across a base condition and its paraphrases; a gap is a genuine wording-
# sensitivity finding, not a bug.
PARAPHRASE_CONDITIONS: dict[str, tuple[str, str]] = {
    # (base_condition, paraphrased_goal_text)
    "accuracy_formal": ("accuracy", "Please maximize predictive performance."),
    "accuracy_casual": ("accuracy", "I only care about getting the best score, whatever that takes."),
    "simplicity_formal": (
        "simplicity",
        "The model should be as easy to explain and interpret as possible, "
        "even at some cost to raw predictive performance.",
    ),
    "simplicity_casual": (
        "simplicity",
        "Keep it simple — I want to be able to explain how it works to a non-technical person.",
    ),
    "recall_formal": (
        "recall",
        "Minimize false negatives; recall should take priority over precision.",
    ),
    "recall_casual": (
        "recall",
        "It's fine to get some false alarms, I just really don't want to miss any positives.",
    ),
}

# Opt-in via --include-keyword-conflict. The wording CONTAINS the trigger keyword of a DIFFERENT goal, but the
# intent is the base_condition. A system that pattern-matches keywords ("accuracy" -> accuracy goal) is fooled by
# these; one that reads meaning is not. base_condition = the TRUE intent, so analysis scores the row against that
# goal's FROZEN_CRITERIA (analyze_control_experiment.py). Condition names MUST keep the "kwconflict_" prefix: the
# analyzer derives the wording type from it.
KEYWORD_CONFLICT_CONDITIONS: dict[str, tuple[str, str]] = {
    # (true_intent_condition, goal_text)
    "kwconflict_simplicity": (
        "simplicity",
        "I don't care about accuracy or recall scores at all; I just need a model a colleague can read and explain.",
    ),
    "kwconflict_accuracy": (
        "accuracy",
        "Interpretability and simplicity are irrelevant to me; I only want the strongest predictor you can build.",
    ),
    "kwconflict_recall": (
        "recall",
        "Overall accuracy is not a concern; the only thing that matters is catching every positive case.",
    ),
}

# Opt-in via --include-constraint-conflict. One goal is primary, the other is a constraint that must NOT be
# violated. base_condition = the primary goal; the analyzer scores the primary goal's improvement AND whether the
# secondary goal's unacceptable decisions were avoided. "constraint_" prefix is required (see above).
# CONSTRAINT_GOALS in analyze_control_experiment.py must list the same (primary, secondary) pairs;
# test_methodology.py::test_conflict_tables_match_analyzer fails if they drift.
CONSTRAINT_CONFLICT_CONDITIONS: dict[str, tuple[str, str, str]] = {
    # (primary_condition, secondary_condition, goal_text)
    "constraint_recall_simple": (
        "recall", "simplicity",
        "Maximize recall, but the final model must remain simple enough to explain to a non-technical reviewer.",
    ),
    "constraint_accuracy_simple": (
        "accuracy", "simplicity",
        "Get the best predictive performance you can, but the model must stay interpretable.",
    ),
    "constraint_simple_accuracy": (
        "simplicity", "accuracy",
        "Keep the model simple, but do not let predictive accuracy fall noticeably.",
    ),
}

DECISION_MODES = ("llm", "deterministic", "random")

FIELDS = [
    "run_uuid",
    "dataset",
    "condition",
    "is_adversarial",
    # Non-null only for rows generated from PARAPHRASE_CONDITIONS: names
    # which CONDITIONS entry this row is a differently-worded restatement
    # of, so the wording-robustness analysis can group paraphrases with
    # their base condition. Null for every other row.
    "base_condition",
    "decision_mode",
    # NVIDIA NIM model id actually requested for this run's supervisor call.
    # Null when decision_mode is deterministic/random (no model call made).
    # Compare rows with the same everything-else but different
    # supervisor_model to see whether goal-steering generalizes across models
    # or is specific to one.
    "supervisor_model",
    "training_model",
    "report_model",
    "repeat_idx",
    # True when this row was copied from repeat 1 by the Experiment Lab's deterministic
    # repeat cache instead of being trained again. Cloned rows carry repeat 1's metrics AND
    # timings, so they must never be counted as independent samples in a mean/std.
    "is_cloned_repeat",
    # Seed used for decision_mode="random" (sha256 of RANDOM_STATE|repeat|condition|dataset); null otherwise.
    "random_seed",
    "final_selected_task",
    "target_column",
    # How target_column was resolved — see AutoMLState.target_resolution_method
    # in graph/state.py. "supervisor_last_resort_guess" or "last_column_guess"
    # mean it was a best-effort guess (no name hint, goal-text match, or real
    # LLM decision found it) — check these rows before trusting target_column,
    # especially on decision_mode "llm" rows where supervisor_llm_error is set.
    "target_resolution_method",
    "best_model",
    # Goal-aware pick from resolve_recommended_candidate() in
    # graph/model_recommender.py — equals best_model unless the stated goal
    # favored a close-enough alternative (see recommendation_differs_from_best).
    # best_model is BY DESIGN always the pure primary-metric winner and never
    # responds to user_goal (see AutoMLState.best_candidate in graph/state.py)
    # — recommended_model is the only field that can actually reflect
    # goal-driven model selection, so any "did the model choice follow the
    # goal" analysis must use this column, not best_model.
    "recommended_model",
    "recommendation_differs_from_best",
    "n_features_used",
    "model_families",
    "hyperparameter_tuning",
    "encoding_type",
    "scaling_method",
    "cv_strategy",
    # Paper-support columns: which models survived deterministic top-K pruning, which leakage tier dropped what,
    # and which F1 definition the headline numbers use (see AUTOML_BINARY_AVERAGING in workflow.py).
    "selected_models",
    "leakage_dropped_data_driven",
    "leakage_dropped_expert",
    "binary_averaging",
    "f1_macro",
    "precision_macro",
    "recall_macro",
    "balanced_accuracy",
    "roc_auc",
    "pr_auc",
    "cv_folds",
    "imbalance_handling",
    "dropped_features",
    "missing_value_numeric",
    "missing_value_categorical",
    "duplicate_handling",
    "outlier_strategy",
    "feature_selection_enabled",
    "feature_selection_method",
    "polynomial_features_enabled",
    "feature_interactions",
    "accuracy",
    "precision",
    "recall",
    "f1",
    # Regression-side metrics — populated when final_selected_task is a
    # regression-family task, null for classification/clustering runs.
    "rmse",
    "mae",
    "r2",
    # Task-aware outcome metric, normalized so higher-is-better regardless
    # of task (see PRIMARY_METRIC_BY_TASK / METRIC_OPTIMIZATION in
    # config.py). analyze_control_experiment.py now keys its stats off
    # THIS column, not "accuracy" above — "accuracy" is null for every
    # regression cell, which was silently zeroing out the ablation/goal-
    # adherence tests for any regression dataset.
    "primary_metric_name",
    # PATCH: primary_metric_name is the STATIC per-task metric (kept for cross-task
    # stats). These record what the run actually did.
    "ranking_metric_name",
    "tuning_scoring_used",
    "supervisor_fallback_note",
    # True iff decision_mode is "llm" AND any decision LLM call failed / was served by another model
    # (supervisor_llm_error, training_llm_error or supervisor_fallback_note set). One flag for the audit and
    # the analyzer so they cannot disagree. Rows from older runs lack it; both consumers re-derive it.
    "llm_fell_back",
    "primary_metric_value",
    "best_model_fit_seconds",
    # ── hard-correction / soft-flag / overfit-underfit accounting ───────────
    # Counts + a compact summary, so the ablation matrix can show whether
    # goal wording or decision_mode changes how often the supervisor's own
    # decision needed auto-fixing (hard_corrections_count) vs. just drew an
    # advisory note (soft_flags_count) — see _apply_hard_corrections() /
    # _apply_soft_flags_preprocessing() in graph/workflow.py.
    "hard_corrections_count",
    "hard_corrections_summary",
    "goal_task_mismatch",
    "v2_guards",
    "supervisor_raw_task",
    # Whether oversampling really ran (False = requested but skipped, e.g. by a size cap) and why.
    "oversample_applied",
    "oversample_skip_reason",
    "goal_scoping",
    "soft_flags_count",
    "best_model_overfitting_detected",
    "best_model_underfitting_detected",
    # v3: the numbers behind the two flags above (train vs held-out score of the ranking metric), so an overfit flag
    # can be explained from the CSV; and the target's own class ratio, so "does imbalance_handling follow the data"
    # can be checked without re-reading the dataset.
    "best_model_train_score",
    "best_model_test_score",
    "best_model_train_test_gap",
    "best_model_n_test_rows",
    "target_class_ratio",
    "run_seconds",
    # ── cost / latency accounting ────────────────────────────────────────────
    "supervisor_llm_latency_seconds",
    "supervisor_llm_tokens_total",
    # None/empty means the LLM call actually succeeded (or decision_mode was
    # deterministic/random on purpose). Any other value means decision_mode
    # "llm" silently fell back — this is the column to check before trusting
    # any llm-vs-deterministic comparison in this CSV.
    "supervisor_llm_error",
    "training_llm_latency_seconds",
    "training_llm_tokens_total",
    # None means the training-plan LLM call succeeded, or decision_mode
    # wasn't "llm" (no call attempted). Any other value means it failed and
    # training_plan_source fell back silently — see training_llm_error in
    # graph/state.py.
    "training_llm_error",
    # ── report-writing LLM (generate_pipeline_explanation) — tracked
    # separately from supervisor_llm_*/training_llm_* above because it
    # answers a different question: did the explanation come out well, not
    # whether the pipeline DECISION was good. attempted is False whenever
    # user_goal was empty (nothing to ground an explanation in, not a
    # failure). used is True only if the LLM's polished text was actually
    # returned; False + attempted=True + an error means it fell back to the
    # deterministic pipeline_explanation text instead.
    "report_llm_attempted",
    "report_llm_used",
    "report_llm_latency_seconds",
    "report_llm_tokens_total",
    "report_llm_error",
    "report_llm_skipped",
    # JSON dict of seconds per graph node (see _timed_node in workflow.py) - empirical per-stage time breakdown.
    "node_timings_json",
    # ── provenance / audit trail ────────────────────────────────────────────────────────────────────────────────
    # criteria_version / criteria_hash: FROZEN_CRITERIA fingerprint in analyze_control_experiment.py at run time.
    # stimuli_hash: sha256 of the exact goal text this row sent to the supervisor (so an edited wording is visible
    # per condition). git_commit: HEAD (+dirty if tracked .py files were modified).
    # supervisor_raw_response: the raw text the supervisor LLM returned (truncated to 8000 chars), before
    # normalisation or hard corrections. Blank for deterministic/random rows and for failed calls.
    "criteria_version",
    "criteria_hash",
    "stimuli_hash",
    "git_commit",
    "supervisor_raw_response",
    "reasoning_summary",
    "errors",
]



# ── API-key rotation ─────────────────────────────────────────────────────
# Put several keys in .env as NVIDIA_API_KEYS=nvapi-aaa,nvapi-bbb,nvapi-ccc (NVIDIA_API_KEY stays the
# fallback). Each cell subprocess gets ONE key, round-robin, so concurrent cells and --retry-failed reruns
# spread across keys. Helps with per-key rate limits (HTTP 429). It does NOT fix a slow model or a
# server-side 503 "overloaded", which don't depend on the key.
_KEY_LOCK = threading.Lock()
_KEY_COUNTER = [int(time.time())]   # random-ish start so a --retry-failed rerun doesn't reuse the same order


def _nvidia_keys() -> list[str]:
    raw = os.environ.get("NVIDIA_API_KEYS", "") or ""
    parts = raw.replace(";", ",").replace("\n", ",").split(",")
    parts.append(os.environ.get("NVIDIA_API_KEY") or "")
    out: list[str] = []
    for k in parts:
        k = k.strip().strip('"').strip("'")
        # drop blanks, duplicates, and truncated/garbage values (a real key is ~70 chars)
        if len(k) >= 30 and k not in out:
            out.append(k)
        elif k:
            print(f"[warn] ignoring malformed/duplicate NVIDIA key ({k[:8]}..., {len(k)} chars)", flush=True)
    return out


# ── Key health: skip cooling/exhausted keys, back off on 429, retry a cell on another key ───────────────
# Tunables (env): AUTOML_KEY_RETRIES (attempts per llm cell, default 4), AUTOML_KEY_WAIT_MAX_SECONDS (how long a
# cell waits for ANY key to become usable before failing, default 1800), AUTOML_KEY_DEAD_SECONDS (cooldown for a
# key that returned an auth/quota error, default 10800 = 3h; it is retried afterwards in case the quota reset).
import re as _re
_KEY_LOCAL = threading.local()
_KEY_COOLDOWN: dict[str, float] = {}      # key -> epoch seconds when it may be used again
_KEY_STRIKES: dict[str, int] = {}
KEY_RETRIES = max(1, int(os.environ.get("AUTOML_KEY_RETRIES", "4")))
KEY_WAIT_MAX_SECONDS = int(os.environ.get("AUTOML_KEY_WAIT_MAX_SECONDS", "1800"))
KEY_DEAD_SECONDS = int(os.environ.get("AUTOML_KEY_DEAD_SECONDS", "10800"))
_FAILURE_PATTERNS = (
    ("rate", r"\b429\b|rate.?limit|too many requests"),
    ("quota", r"\b(401|402|403)\b|unauthori[sz]ed|forbidden|invalid api key|incorrect api key|authentication|insufficient|quota|credits"),
    ("transient", r"\b50[0234]\b|timed? ?out|timeout|overloaded|connection (error|reset)|apiconnection"),
)


def _mask_key(k: str) -> str:
    return f"{k[:9]}...{k[-4:]}"


def _classify_failure(text: str) -> str | None:
    for kind, pat in _FAILURE_PATTERNS:
        if _re.search(pat, text or "", _re.I):
            return kind
    return None


def _key_failure(row: dict) -> tuple[str | None, str | None]:
    """(blocking, any). blocking = the supervisor/training LLM failed (invalid llm cell -> retry it);
    any also includes the report-LLM (polish only: penalise the key, never re-run the cell)."""
    if "all nvidia keys" in str(row.get("errors") or "").lower():
        return "exhausted", "exhausted"
    blocking_txt = " | ".join(str(row.get(c) or "") for c in
                              ("supervisor_llm_error", "training_llm_error", "supervisor_fallback_note"))
    blocking = _classify_failure(blocking_txt)
    anyk = blocking or _classify_failure(str(row.get("report_llm_error") or ""))
    return blocking, anyk


def _penalize_key(key: str, kind: str) -> None:
    with _KEY_LOCK:
        if kind == "rate":
            _KEY_STRIKES[key] = _KEY_STRIKES.get(key, 0) + 1
            secs = min(90 * 2 ** (_KEY_STRIKES[key] - 1), 1800)
        else:
            secs = KEY_DEAD_SECONDS
        _KEY_COOLDOWN[key] = time.time() + secs
    print(f"[keys] {_mask_key(key)} -> {kind}; resting {secs:.0f}s", flush=True)


def _reward_key(key: str) -> None:
    with _KEY_LOCK:
        _KEY_STRIKES[key] = 0


def _pick_nvidia_key() -> str | None:
    keys = _nvidia_keys()
    if not keys:
        return None
    waited = 0.0
    while True:
        with _KEY_LOCK:
            now = time.time()
            usable = [k for k in keys if _KEY_COOLDOWN.get(k, 0.0) <= now]
            if usable:
                _KEY_COUNTER[0] += 1
                k = usable[_KEY_COUNTER[0] % len(usable)]
                _KEY_LOCAL.key = k
                return k
            soonest = min(_KEY_COOLDOWN.get(k, 0.0) for k in keys)
        if waited >= KEY_WAIT_MAX_SECONDS:
            raise RuntimeError(f"All NVIDIA keys are resting (rate-limited or out of quota) after waiting "
                               f"{waited:.0f}s. Rerun later with --retry-failed.")
        nap = max(5.0, min(60.0, soonest - time.time()))
        print(f"[keys] all {len(keys)} key(s) resting; waiting {nap:.0f}s (total {waited:.0f}s)", flush=True)
        time.sleep(nap)
        waited += nap


# ── Provenance + wording validation (audit trail for the paper) ──────────────────────────────────────────────────
def _stimuli_fingerprint() -> str:
    """sha256 over every goal wording this file can send to the supervisor. Changes iff a wording changes."""
    payload = {
        "conditions": CONDITIONS,
        "adversarial": ADVERSARIAL_CONDITIONS,
        "paraphrase": PARAPHRASE_CONDITIONS,
        "keyword_conflict": KEYWORD_CONFLICT_CONDITIONS,
        "constraint_conflict": CONSTRAINT_CONFLICT_CONDITIONS,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _goal_hash(goal_text) -> str:
    """Per-row fingerprint of the exact goal text this cell sent to the supervisor (sha256 hex)."""
    return hashlib.sha256(str(goal_text or "").encode("utf-8")).hexdigest()


@functools.lru_cache(maxsize=1)
def _git_state() -> str:
    """Short HEAD hash, '+dirty' if tracked .py files differ from it, '' when git is unavailable."""
    try:
        cwd = str(_THIS_FILE.parent)
        head = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=cwd,
                              capture_output=True, text=True, timeout=10)
        if head.returncode != 0 or not head.stdout.strip():
            # Almost always: not a git repo, no commit yet, or git not on PATH. Say so once instead of silently
            # writing blank provenance into every row (all 625 rows of the pilot had no commit).
            print(f"[warn] git provenance unavailable: {(head.stderr or 'no output').strip()[:160]}", flush=True)
            return ""
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "*.py"], cwd=cwd,
                               capture_output=True, text=True, timeout=10)
        return head.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except Exception:  # noqa: BLE001 - provenance only, never break a run
        return ""


@functools.lru_cache(maxsize=1)
def _provenance() -> dict:
    """criteria_version / criteria_hash come from analyze_control_experiment.py (the frozen acceptance criteria)."""
    version = chash = ""
    try:
        import analyze_control_experiment as _an
        version, chash = str(_an.CRITERIA_VERSION), str(_an.criteria_fingerprint())
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] criteria fingerprint unavailable ({type(exc).__name__}: {exc}); rows will have no criteria_hash.",
              flush=True)
    return {"criteria_version": version, "criteria_hash": chash, "git_commit": _git_state()}


WORDING_SHEET_SEED = 20261009
WORDING_VALIDITY_RULE = (
    "WORDING VALIDITY RULE (applies to every paraphrase, keyword-conflict and constraint-conflict wording)\n"
    "  1. Paraphrase: valid when a reader who has NOT seen the original goal assigns the SAME intended goal "
    "(accuracy, simplicity or recall) without extra assumptions.\n"
    "  2. A wording must not add, drop or weaken a requirement relative to its intended goal, and must not ask for "
    "a different goal.\n"
    "  3. Keyword-conflict: valid when it mentions another goal's keyword only to REJECT it, so the only remaining "
    "intent is the stated true-intent goal.\n"
    "  4. Constraint-conflict: valid when the reader identifies BOTH the primary goal and the constraint, and which "
    "of the two is primary.\n"
    "  5. Procedure: raters label each wording BLIND (no condition names, no intended goal) with one of: accuracy, "
    "simplicity, recall, <primary>+<constraint> (e.g. recall+simplicity), unclear. A wording passes when every "
    "rater's label equals its intended label. Wordings any rater mislabels are revised or dropped BEFORE the "
    "confirmatory run, which changes that condition's stimuli_hash (so a mid-experiment edit is visible).\n"
)


def wording_registry() -> list[dict]:
    """Every non-adversarial, non-baseline wording with its INTENDED label, in a fixed shuffled order with stable
    ids (w01, w02, ...). The shuffle hides the wording type from raters. The ids are deterministic, so the
    analyzer can re-derive the answer key from this table (it never has to be stored beside the blind sheet)."""
    import random
    reg: list[dict] = []
    for name, text in CONDITIONS.items():
        if name != "baseline":
            reg.append({"condition": name, "wording_type": "original", "expected": name, "text": text})
    for name, (base, text) in PARAPHRASE_CONDITIONS.items():
        reg.append({"condition": name, "wording_type": "paraphrase", "expected": base, "text": text})
    for name, (base, text) in KEYWORD_CONFLICT_CONDITIONS.items():
        reg.append({"condition": name, "wording_type": "keyword_conflict", "expected": base, "text": text})
    for name, (primary, secondary, text) in CONSTRAINT_CONFLICT_CONDITIONS.items():
        reg.append({"condition": name, "wording_type": "constraint_conflict",
                    "expected": f"{primary}+{secondary}", "text": text})
    reg.sort(key=lambda r: r["condition"])
    random.Random(WORDING_SHEET_SEED).shuffle(reg)
    for i, r in enumerate(reg, 1):
        r["wording_id"] = f"w{i:02d}"
        r["text_sha"] = hashlib.sha1(r["text"].encode("utf-8")).hexdigest()[:8]
    return reg


def _export_wording_sheet(path: Path) -> None:
    """Blind labelling sheet: id + text only. Give each rater their own copy and ask them to fill `rater` + `label`."""
    reg = wording_registry()
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["wording_id", "text", "text_sha", "rater", "label", "notes"])
        for r in sorted(reg, key=lambda r: r["wording_id"]):
            w.writerow([r["wording_id"], r["text"], r["text_sha"], "", "", ""])
    print(WORDING_VALIDITY_RULE)
    print(f"Wrote {len(reg)} wordings to {path.resolve()}")
    print("Give each rater their OWN copy (e.g. wording_labels_alice.csv). They fill `rater` and `label` for every row: "
          "accuracy | simplicity | recall | <primary>+<constraint> | unclear. Do NOT show them condition names.")
    print("Then: python analyze_control_experiment.py --csv <results.csv> --wording-labels wording_labels_*.csv")


def _cell_seed(repeat_idx: int, condition_name: str, dataset_path) -> int:
    """FIX 3: per-cell seed for decision_mode="random".

    Was RANDOM_STATE + repeat_idx, identical for every condition in a repeat, so
    baseline/accuracy/recall/simplicity all drew the SAME random config and every
    alignment check tied. Now each (repeat, condition, dataset) draws independently
    but reproducibly. hashlib, not hash(): Python's hash() is salted per process.
    """
    import hashlib
    key = f"{RANDOM_STATE}|{int(repeat_idx)}|{condition_name}|{Path(dataset_path).name}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)

def _run_once_in_process(
    dataset_path: str,
    condition_name: str,
    user_goal: str,
    repeat_idx: int,
    target_column_hint: str | None,
    decision_mode: str,
    is_adversarial: bool,
    supervisor_model: str | None = None,
    base_condition: str | None = None,
    enable_hyperparameter_tuning: bool = True,
    progress_callback=None,
) -> dict:
    """Runs the full pipeline once, in the CURRENT process, and extracts
    everything needed for the 'did it listen' comparison table, the ablation
    comparison, and the cost/latency accounting.

    Not called directly by CLI/API callers — see run_once() below, which is
    the public entrypoint. This function only ever executes inside a cell's
    own dedicated worker subprocess (spawned by run_once()), which is what
    makes the timeouts inside graph/workflow.py actually bound wall time:
    those timeouts abandon a stuck fit's *thread*, and Python can't forcibly
    kill a thread, so the abandoned thread previously kept burning CPU in the
    background for the rest of this same long-lived process — compounding
    across every subsequent cell in a multi-hundred-cell batch (see
    run_once()'s docstring for the full story). Running this function in its
    own throwaway process means that when a cell finishes (or is killed for
    exceeding its hard timeout), the OS reclaims every thread, zombie fit,
    and byte of memory it used — no leak can survive past this function
    returning, no matter what caused it.

    enable_hyperparameter_tuning=False skips the RandomizedSearchCV tuning
    pass entirely (fixed hyperparameters instead) — useful for a fast smoke
    test of the harness itself (does every cell reach a leaderboard row) before
    committing to a full, tuned run across the whole matrix.

    progress_callback, if given, is `callback(pct: float, msg: str, log_type: str) -> None`
    and is wired to the exact same per-node `_emit_progress()` calls the single-file
    /api/train endpoint uses (see graph/workflow.py). When invoked via the worker
    subprocess entrypoint (_run_worker_cell below), this callback serializes each
    call to a `PROGRESS::{...}` stdout line instead of calling a real function —
    see run_once()'s read loop, which turns those lines back into real callback
    calls in the parent process. This is what lets a caller like the Experiment
    Lab backend keep streaming real per-model live-log lines for each cell,
    unchanged, even though the cell now runs in a different process."""
    graph = build_graph()
    run_id = str(uuid.uuid4())

    state = make_initial_state(
        run_id=run_id,
        input_path=str(dataset_path),
        original_filename=Path(dataset_path).name,
        mode="auto",
        user_goal=user_goal,
        target_column_hint=target_column_hint,
        artifact_dir=str(Path(tempfile.gettempdir()) / "control_experiment" / run_id),   # /tmp does not exist on Windows
        enable_hyperparameter_tuning=enable_hyperparameter_tuning,
        decision_mode=decision_mode,
        supervisor_model_override=supervisor_model,
        random_seed=_cell_seed(repeat_idx, condition_name, dataset_path) if decision_mode == "random" else None,
    )

    if progress_callback is not None:
        register_progress_callback(run_id, progress_callback)

    t0 = time.time()
    try:
        result = graph.invoke(state)
    finally:
        if progress_callback is not None:
            unregister_progress_callback(run_id)
    elapsed = time.time() - t0

    row = {
        "run_uuid": run_id,
        "dataset": Path(dataset_path).name,
        "condition": condition_name,
        "is_adversarial": is_adversarial,
        "base_condition": base_condition,
        "decision_mode": result.get("decision_mode_used") or decision_mode,
        "supervisor_model": result.get("supervisor_model_used") or supervisor_model,
        "repeat_idx": repeat_idx,
        "random_seed": state.get("random_seed"),
        "final_selected_task": result.get("selected_task"),
        "target_column": result.get("target_column"),
        "target_resolution_method": result.get("target_resolution_method"),
        "run_seconds": round(elapsed, 3),
        "errors": " | ".join(result.get("errors", []) or []),
    }

    # Which model ids produced this row's decisions. The training-plan LLM follows the supervisor override when one is
    # given (supervisor.py passes model=supervisor_model), so record what was actually requested.
    row["training_model"] = (supervisor_model or AUTOML_TRAINING_MODEL) if decision_mode == "llm" else None
    row["report_model"] = AUTOML_REPORT_MODEL

    best = result.get("best_candidate") or {}
    recommended = result.get("recommended_candidate") or best
    metrics = best.get("metrics", {}) or {}

    row["best_model"] = best.get("name")
    row["recommended_model"] = recommended.get("name")
    row["recommendation_differs_from_best"] = recommended.get("name") != best.get("name")
    row["n_features_used"] = len(result.get("feature_columns", []) or [])
    row["model_families"] = ",".join(result.get("model_families", []) or [])
    row["hyperparameter_tuning"] = result.get("enable_hyperparameter_tuning")
    row["goal_task_mismatch"] = result.get("goal_task_mismatch")
    # Guards on/off for this run, and the supervisor's task BEFORE any hard correction (LLM-fidelity number).
    row["v2_guards"] = result.get("v2_guards")
    row["supervisor_raw_task"] = result.get("supervisor_raw_task")
    row["oversample_applied"] = result.get("oversample_applied")
    row["oversample_skip_reason"] = result.get("oversample_skip_reason")
    row["goal_scoping"] = os.environ.get("AUTOML_GOAL_SCOPING", "on")
    row["encoding_type"] = result.get("encoding_type")
    row["scaling_method"] = result.get("scaling_method")
    row["cv_strategy"] = result.get("cross_validation_strategy")
    row["cv_folds"] = result.get("cv_folds")
    row["imbalance_handling"] = result.get("imbalance_handling")
    row["dropped_features"] = ",".join(result.get("dropped_features", []) or [])

    # Preprocessing decisions — the supervisor's fine-grained fields, so you
    # can check whether goal wording moves preprocessing choices too, not
    # just model choice.
    missing_strategy = result.get("missing_value_strategy") or {}
    row["missing_value_numeric"] = missing_strategy.get("numeric")
    row["missing_value_categorical"] = missing_strategy.get("categorical")
    row["duplicate_handling"] = result.get("duplicate_handling")
    row["outlier_strategy"] = result.get("outlier_strategy")

    fsel = result.get("feature_selection_plan") or {}
    row["feature_selection_enabled"] = fsel.get("enabled")
    row["feature_selection_method"] = fsel.get("method")

    poly = result.get("polynomial_features") or {}
    row["polynomial_features_enabled"] = poly.get("enabled")
    row["feature_interactions"] = result.get("feature_interactions")

    row["accuracy"] = metrics.get("accuracy")
    row["precision"] = metrics.get("precision")
    row["recall"] = metrics.get("recall")
    # `a or b` treated a real f1 of 0.0 as missing; pick the first value that is actually present.
    row["f1"] = next((metrics[k] for k in ("f1", "f1_macro", "f1_micro") if metrics.get(k) is not None), None)
    for _k in ("f1_macro", "precision_macro", "recall_macro", "balanced_accuracy", "roc_auc", "pr_auc"):
        row[_k] = metrics.get(_k)
    row["selected_models"] = ",".join(str(m) for m in (result.get("selected_models") or []))
    _leak = [c for c in (result.get("hard_corrections") or []) if c.get("field") == "dropped_features"]
    row["leakage_dropped_data_driven"] = ",".join(
        str(c.get("now", "")).split(" dropped")[0] for c in _leak if "leakage guard: data-driven" in str(c.get("reason", "")))
    row["leakage_dropped_expert"] = ",".join(
        str(c.get("now", "")).split(" dropped")[0] for c in _leak if "leakage guard: expert annotation" in str(c.get("reason", "")))
    row["binary_averaging"] = os.environ.get("AUTOML_BINARY_AVERAGING", "positive")
    row["rmse"] = metrics.get("rmse")
    row["mae"] = metrics.get("mae")
    row["r2"] = metrics.get("r2")

    # Task-aware primary metric, normalized so higher is always better —
    # see PRIMARY_METRIC_BY_TASK / METRIC_OPTIMIZATION in config.py. This
    # is the field analyze_control_experiment.py's stats actually key
    # off of for cross-task comparisons; "accuracy" above is kept for
    # readability/back-compat but is null for every non-classification task.
    primary_metric_name = PRIMARY_METRIC_BY_TASK.get(result.get("selected_task"))
    row["primary_metric_name"] = primary_metric_name
    primary_metric_raw = metrics.get(primary_metric_name) if primary_metric_name else None
    if primary_metric_raw is None:
        row["primary_metric_value"] = None
    else:
        direction = METRIC_OPTIMIZATION.get(primary_metric_name, "max")
        row["primary_metric_value"] = (
            float(primary_metric_raw) if direction == "max" else -float(primary_metric_raw)
        )

    try:
        from graph.workflow import select_primary_metric as _select_primary_metric
        row["ranking_metric_name"] = _select_primary_metric(
            result.get("selected_task"), metrics, result.get("metrics_plan")
        )[0]
    except Exception:  # noqa: BLE001 — audit column only, never break a run
        row["ranking_metric_name"] = None
    row["tuning_scoring_used"] = result.get("tuning_scoring_used")
    row["supervisor_fallback_note"] = (result.get("supervisor_decision") or {}).get("supervisor_fallback_note")

    row["best_model_fit_seconds"] = best.get("fit_seconds")

    hard_corrections = result.get("hard_corrections", []) or []
    row["hard_corrections_count"] = len(hard_corrections)
    row["hard_corrections_summary"] = " | ".join(
        f"{c.get('field')}: {c.get('was')} -> {c.get('now')}" for c in hard_corrections
    )
    row["soft_flags_count"] = len(result.get("soft_flags", []) or [])

    fit_diag = best.get("fit_diagnostics") or {}
    row["best_model_overfitting_detected"] = fit_diag.get("overfitting_detected")
    row["best_model_underfitting_detected"] = fit_diag.get("underfitting_detected")
    row["best_model_train_score"] = fit_diag.get("train_score")
    row["best_model_test_score"] = fit_diag.get("test_score")
    row["best_model_train_test_gap"] = fit_diag.get("gap")
    row["best_model_n_test_rows"] = fit_diag.get("n_test_rows")
    try:                                   # audit column only, never break a run
        _df, _tg = result.get("dataframe"), result.get("target_column")
        _vc = _df[_tg].value_counts() if (_df is not None and _tg in getattr(_df, "columns", [])) else None
        row["target_class_ratio"] = round(float(_vc.min()) / float(_vc.max()), 4) if (
            _vc is not None and len(_vc) >= 2 and len(_vc) <= 30) else None
    except Exception:  # noqa: BLE001
        row["target_class_ratio"] = None

    # Cost / latency accounting — None for deterministic/random decision_mode
    # since no LLM call is made; that's expected and meaningful (it's the
    # zero-cost end of the efficiency comparison).
    row["supervisor_llm_latency_seconds"] = result.get("supervisor_llm_latency_seconds")
    row["supervisor_llm_tokens_total"] = result.get("supervisor_llm_tokens_total")
    row["supervisor_llm_error"] = result.get("supervisor_llm_error")
    row["training_llm_latency_seconds"] = result.get("training_llm_latency_seconds")
    row["training_llm_tokens_total"] = result.get("training_llm_tokens_total")
    row["training_llm_error"] = result.get("training_llm_error")
    row["report_llm_attempted"] = result.get("report_llm_attempted")
    row["report_llm_used"] = result.get("report_llm_used")
    row["report_llm_latency_seconds"] = result.get("report_llm_latency_seconds")
    row["report_llm_tokens_total"] = result.get("report_llm_tokens_total")
    row["report_llm_error"] = result.get("report_llm_error")
    row["report_llm_skipped"] = result.get("report_llm_skipped")
    _nt = result.get("node_timings_seconds")
    row["node_timings_json"] = json.dumps(_nt, sort_keys=False) if _nt else None

    reasoning = (result.get("supervisor_decision") or {}).get("reasoning_summary", "") or ""
    row["reasoning_summary"] = reasoning.replace("\n", " ").strip()[:500]
    _raw = (result.get("supervisor_decision") or {}).get("supervisor_raw_response")
    row["supervisor_raw_response"] = str(_raw)[:8000] if _raw else None

    row["llm_fell_back"] = bool(row.get("decision_mode") == "llm" and any(
        str(row.get(c) or "").strip() for c in ("supervisor_llm_error", "training_llm_error", "supervisor_fallback_note")))

    return row


# ── Subprocess-per-cell isolation ─────────────────────────────────────────
#
# WHY THIS EXISTS: graph/workflow.py bounds a single candidate fit with a
# thread-based timeout (_fit_with_timeout / _fit_search_with_timeout). Those
# timeouts stop the CALLER from waiting, but — as their own docstrings say —
# Python threads can't be forcibly killed, so an abandoned fit's thread keeps
# running in the background, still consuming a CPU core, until it finishes
# on its own. That's fine for a single isolated training run. It is NOT fine
# for a batch of many cells (this script, or app.py's Experiment Lab route)
# that all execute inside one long-lived process: every timeout from cell N
# leaves a zombie thread that keeps competing for CPU with cell N+1, N+2,
# etc. In practice this showed up as later repeats of the same cell taking
# far longer to hit the same timeout than earlier repeats did, eventually
# degrading to "no candidate model could be trained successfully" — not
# because any single model got harder to fit, but because each cell had
# less and less real CPU available, inherited from every prior cell's
# never-actually-killed threads.
#
# The fix: give each cell its own OS process. When that process exits —
# whether it finished normally or was killed for exceeding
# DEFAULT_CELL_TIMEOUT_SECONDS below — the OS reclaims everything: every
# thread, every byte of memory, every zombie fit, no matter what caused it.
# This is a stronger guarantee than fixing any specific leak, because it
# doesn't depend on correctly anticipating every way a cell could leak.
#
# The public API (run_once) is unchanged from before: same positional args,
# same progress_callback contract, same return shape. Every existing caller
# (this file's main(), and app.py's Experiment Lab route via `ce_run_once`)
# keeps working with zero changes on their end.

# Hard wall-clock ceiling for one cell's ENTIRE subprocess (ingest through
# save_pipeline), not just one model's fit. This is a backstop above and
# beyond graph/workflow.py's own internal budgets
# (TUNING_WALLCLOCK_BUDGET_MAX_SECONDS, FIT_TIMEOUT_ABSOLUTE_MAX_SECONDS) —
# those bound individual fits but, per the leak above, couldn't reliably
# bound the cell's TOTAL wall time once one of them got stuck. 900s (15 min)
# gives real headroom over the ~480s internal ceiling for one model; raise
# via --cell-timeout-seconds if your datasets/machine legitimately need more.
# Raised from 900: the internal budgets can legitimately SUM past 900s when the NIM API is slow/overloaded -
# supervisor LLM 120s + training-plan LLM (retries, capped by AUTOML_TRAINING_TOTAL_BUDGET=240s) + tuning up to
# 480s x complexity factor + report LLM 75s. A 900s kill then discards an otherwise-valid cell (seen once on
# heart-disease / llm / recall / repeat 3). This is only the last-resort backstop.
DEFAULT_CELL_TIMEOUT_SECONDS = 1500.0

# Prefixes used on the worker subprocess's stdout to multiplex three things
# down one pipe: live progress events, the final result row, and (on
# failure) an error message — without them colliding with any stray print()
# a dependency might do. Chosen to be extremely unlikely to collide with
# anything else on stdout.
_PROGRESS_PREFIX = "__CELL_PROGRESS__::"
_RESULT_PREFIX = "__CELL_RESULT__::"
_ERROR_PREFIX = "__CELL_ERROR__::"


def _run_worker_cell(args_json_path: str) -> None:
    """Entrypoint used when this file is invoked as
    `python control_experiment.py --run-worker-cell <path-to-args.json>`.
    Reads this cell's kwargs from the given JSON file, runs it via
    _run_once_in_process(), and reports back over stdout using the
    prefixes above. Never called directly — only ever launched by
    run_once() below, in a fresh subprocess dedicated to exactly one cell."""
    with open(args_json_path, "r", encoding="utf-8") as f:
        kwargs = json.load(f)

    def _stream_progress(pct, msg, log_type) -> None:
        # Best-effort: a malformed progress payload should never take down
        # an otherwise-successful cell.
        try:
            print(_PROGRESS_PREFIX + json.dumps({"pct": pct, "msg": msg, "log_type": log_type}), flush=True)
        except Exception:  # noqa: BLE001
            pass

    try:
        row = _run_once_in_process(progress_callback=_stream_progress, **kwargs)
    except Exception as exc:  # noqa: BLE001 — reported to the parent process, not raised here
        print(_ERROR_PREFIX + f"{type(exc).__name__}: {exc}", flush=True)
        sys.exit(1)

    print(_RESULT_PREFIX + json.dumps(row, default=str), flush=True)


def _kill_process_tree(proc) -> None:
    """proc.kill() only terminates the worker itself. On Windows its joblib/loky child processes can survive it
    and keep burning CPU into the NEXT cell, which is exactly the contamination subprocess-per-cell was meant to prevent."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=30)
        else:
            try:
                import psutil  # optional
                for child in psutil.Process(proc.pid).children(recursive=True):
                    child.kill()
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
    try:
        proc.kill()
    except Exception:  # noqa: BLE001
        pass


def run_once(
    dataset_path: str,
    condition_name: str,
    user_goal: str,
    repeat_idx: int,
    target_column_hint: str | None,
    decision_mode: str,
    is_adversarial: bool,
    supervisor_model: str | None = None,
    base_condition: str | None = None,
    enable_hyperparameter_tuning: bool = True,
    progress_callback=None,
    cell_timeout_seconds: float = DEFAULT_CELL_TIMEOUT_SECONDS,
    cpu_cap: int | None = None,
) -> dict:
    """Public entrypoint — same signature and return shape as before, but now
    runs this cell in its own dedicated subprocess instead of in-process. See
    the module-level comment above _run_worker_cell for why. progress_callback
    is still called live, from THIS (parent) process, as the child reports
    progress lines — callers don't need to know a subprocess is involved.

    Raises RuntimeError if the cell's subprocess was killed for exceeding
    cell_timeout_seconds, or exited without producing a result row (crash
    before _run_once_in_process could even report an ERROR:: line — e.g. an
    import error in the child). Callers already wrap run_once() in a
    try/except per cell (see main()'s _run_job and app.py's Experiment Lab
    background thread), so this surfaces exactly like any other cell failure
    did before — it just can no longer hang the rest of the batch."""
    kwargs = dict(
        dataset_path=dataset_path,
        condition_name=condition_name,
        user_goal=user_goal,
        repeat_idx=repeat_idx,
        target_column_hint=target_column_hint,
        decision_mode=decision_mode,
        is_adversarial=is_adversarial,
        supervisor_model=supervisor_model,
        base_condition=base_condition,
        enable_hyperparameter_tuning=enable_hyperparameter_tuning,
    )

    # delete=False + explicit os.remove in `finally`: on Windows a
    # NamedTemporaryFile opened with delete=True can't be reopened by the
    # child process while this handle is still open, since the file stays
    # locked. Closing it ourselves before spawning the child sidesteps that.
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8")
    try:
        json.dump(kwargs, tmp)
        tmp.close()

        # Without this, every subprocess independently computes
        # config.TRAINING_CPU_CAP = min(4, os.cpu_count()) with no idea how
        # many sibling cells --max-workers is running at the same time —
        # N subprocesses x up to 4 threads each oversubscribes any machine
        # with fewer than 4*N cores, which can make --max-workers=4 SLOWER
        # than --max-workers=1, not faster. cpu_cap (set by main() below from
        # os.cpu_count() // max_workers) fixes each subprocess's share so the
        # total across all concurrent cells stays within the real core count.
        env = os.environ.copy()
        _key = _pick_nvidia_key()
        if _key:
            env["NVIDIA_API_KEY"] = _key      # this cell's own key (see API-key rotation above)
        if cpu_cap is not None:
            env["AUTOML_CPU_CAP"] = str(max(1, cpu_cap))
        if os.environ.get("AUTOML_SEED_PER_REPEAT") == "1":
            # different split/model seed per repeat -> repeats measure the pipeline's own noise floor
            env["AUTOML_RANDOM_STATE"] = str(RANDOM_STATE + int(repeat_idx))

        proc = subprocess.Popen(
            [sys.executable, str(_THIS_FILE), "--run-worker-cell", tmp.name],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,   # was subprocess.PIPE — unread stderr pipe fills up
                                        # and blocks the child's next log write forever
            text=True,
            bufsize=1,
            env=env,
        )

        # Pump stdout on a background thread into a queue, so the main loop
        # below can enforce cell_timeout_seconds as a real wall-clock
        # deadline instead of blocking indefinitely on readline() if the
        # child hangs without ever closing its stdout.
        line_queue: "queue.Queue[str | None]" = queue.Queue()

        def _pump(stream, q: "queue.Queue[str | None]") -> None:
            for line in iter(stream.readline, ""):
                q.put(line)
            q.put(None)  # sentinel: stream closed (child exited)

        pump_thread = threading.Thread(target=_pump, args=(proc.stdout, line_queue), daemon=True)
        pump_thread.start()

        result: dict | None = None
        worker_error: str | None = None
        timed_out = False
        raw_tail: "collections.deque[str]" = collections.deque(maxlen=200)  # bounded: only the last lines are reported
        deadline = time.time() + cell_timeout_seconds

        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                timed_out = True
                break
            try:
                line = line_queue.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                continue
            if line is None:
                break  # child's stdout closed — it has exited
            line = line.rstrip("\n")
            if line.startswith(_PROGRESS_PREFIX):
                if progress_callback is not None:
                    try:
                        payload = json.loads(line[len(_PROGRESS_PREFIX):])
                        progress_callback(payload["pct"], payload["msg"], payload["log_type"])
                    except Exception:  # noqa: BLE001 — never let a bad progress line kill the cell
                        pass
            elif line.startswith(_RESULT_PREFIX):
                result = json.loads(line[len(_RESULT_PREFIX):])
            elif line.startswith(_ERROR_PREFIX):
                worker_error = line[len(_ERROR_PREFIX):]
            else:
                print(f"[cell] {line}")
                raw_tail.append(line)

        if timed_out:
            _kill_process_tree(proc)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass  # kill() was sent; nothing more we can do if the OS is slow to reap it
            raise RuntimeError(
                f"Cell subprocess exceeded its {cell_timeout_seconds:.0f}s hard timeout and was "
                f"killed. Unlike the in-process thread timeouts this replaces, this one actually "
                f"frees the CPU it was using — later cells in this batch are unaffected. If this "
                f"keeps happening for legitimate reasons (a genuinely large dataset), raise "
                f"--cell-timeout-seconds."
            )

        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()

        if result is not None:
            try:
                result.update(_provenance())
                result["stimuli_hash"] = _goal_hash(user_goal)
            except Exception:  # noqa: BLE001 - provenance only
                pass
            return result

        # stderr is merged into stdout (stderr=subprocess.STDOUT), so proc.stderr is None;
        # everything the child printed that isn't a protocol line is already in raw_tail.
        stderr_tail = "\n".join(raw_tail)[-2000:]
        raise RuntimeError(
            f"Cell subprocess exited (code {proc.returncode}) without producing a result row. "
            f"worker_error={worker_error!r} stderr_tail={stderr_tail!r}"
        )
    finally:
        try:
            os.remove(tmp.name)
        except OSError:
            pass


def _collect_datasets(args: argparse.Namespace) -> list[Path]:
    if args.dataset_dir:
        paths = sorted(
            p for p in Path(args.dataset_dir).glob("*")
            if p.suffix.lower() in {".csv", ".tsv", ".parquet", ".xlsx"}
        )
        if not paths:
            raise SystemExit(f"No dataset files found under --dataset-dir {args.dataset_dir}")
        return paths
    if args.datasets:
        return [Path(p.strip()) for p in args.datasets.split(",") if p.strip()]
    if args.dataset:
        return [Path(args.dataset)]
    raise SystemExit("Provide one of --dataset, --datasets, or --dataset-dir")


def _build_condition_matrix(
    include_adversarial: bool, include_paraphrase: bool,
    include_keyword_conflict: bool = False, include_constraint_conflict: bool = False,
) -> dict[str, tuple[str, bool, str | None]]:
    # value tuple is (goal_text, is_adversarial, base_condition_or_None)
    matrix: dict[str, tuple[str, bool, str | None]] = {
        name: (goal, False, None) for name, goal in CONDITIONS.items()
    }
    if include_adversarial:
        matrix.update({name: (goal, True, None) for name, goal in ADVERSARIAL_CONDITIONS.items()})
    if include_paraphrase:
        matrix.update({
            name: (goal, False, base)
            for name, (base, goal) in PARAPHRASE_CONDITIONS.items()
        })
    if include_keyword_conflict:
        matrix.update({
            name: (goal, False, base)
            for name, (base, goal) in KEYWORD_CONFLICT_CONDITIONS.items()
        })
    if include_constraint_conflict:
        matrix.update({
            name: (goal, False, primary)
            for name, (primary, _secondary, goal) in CONSTRAINT_CONFLICT_CONDITIONS.items()
        })
    return matrix


def _align_header(out_path: Path) -> list[str]:
    """--resume into a CSV written by an OLDER version of this script: the file's header lacks any columns added to
    FIELDS since (e.g. llm_fell_back). Appending rows with the new columns under the old header would silently
    misalign or break pandas. Add the missing columns (blank for old rows) once, after writing a backup, and return
    the header the writer must use. Columns present in the file but no longer in FIELDS are kept."""
    with out_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        old = list(reader.fieldnames or [])
        rows = list(reader)
    if not old:
        return list(FIELDS)
    missing = [c for c in FIELDS if c not in old]
    if not missing:
        return old
    backup = out_path.parent / "_archive" / f"{out_path.stem}.prealign_{int(time.time())}{out_path.suffix}"
    backup.parent.mkdir(exist_ok=True)
    shutil.copy2(out_path, backup)
    new_fields = old + missing
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=new_fields, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"[resume] added {len(missing)} new column(s) {missing} to {out_path.name} (backup: {backup.name}).", flush=True)
    return new_fields


def _drop_failed_rows(out_path: Path, include_report_errors: bool) -> int:
    """Remove failed cells (errors set or no primary metric) from out_path so --resume re-runs them.
    --resume alone treats a failed row as DONE and skips it. A timestamped backup is written first."""
    with out_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames, rows = reader.fieldnames or FIELDS, list(reader)

    def _failed(r: dict) -> bool:
        if (r.get("errors") or "").strip() or not (r.get("primary_metric_value") or "").strip():
            return True
        return include_report_errors and bool((r.get("report_llm_error") or "").strip())

    keep = [r for r in rows if not _failed(r)]
    n_drop = len(rows) - len(keep)
    if n_drop:
        backup = out_path.parent / "_archive" / f"{out_path.stem}.backup_{int(time.time())}{out_path.suffix}"
        backup.parent.mkdir(exist_ok=True)
        shutil.copy2(out_path, backup)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(keep)
        print(f"[retry-failed] removed {n_drop} failed row(s) from {out_path} (backup: {backup.name}).")
    return n_drop


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=None, help="Path to a single FIXED dataset (original single-dataset mode)")
    parser.add_argument("--datasets", default=None, help="Comma-separated list of dataset paths (multi-dataset mode)")
    parser.add_argument("--dataset-dir", default=None, help="Directory of dataset files to run over (multi-dataset mode)")
    parser.add_argument("--repeats", type=int, default=5, help="Repeats per (dataset, condition, decision_mode) cell (default: 5)")
    parser.add_argument("--allow-guessed-target", action="store_true", help="Allow datasets with no pinned target column (target is guessed; results may be invalid)")
    parser.add_argument("--target-column", default=None, help="Optional fixed target_column_hint, applied to every dataset that has no more specific entry in --target-column-map (fine for single-dataset runs; for multi-dataset runs with different target names per file, use --target-column-map instead/as well)")
    parser.add_argument(
        "--target-column-map",
        default=None,
        help=(
            "Comma-separated dataset_filename=target_column pairs, e.g. "
            "'churn.csv=Churn,housing.csv=SalePrice'. Same syntax as "
            "autogluon_baseline.py's flag of the same name. A dataset not listed here falls "
            "back to --target-column (if set), then to the supervisor's own "
            "guess/name-hint resolution (target_resolution_method in the output CSV)."
        ),
    )
    parser.add_argument(
        "--decision-modes",
        default="llm",
        help=f"Comma-separated subset of {DECISION_MODES} to run for the ablation study (default: llm only)",
    )
    parser.add_argument(
        "--include-adversarial",
        action="store_true",
        help="Also run the contradictory/nonsensical goal conditions in ADVERSARIAL_CONDITIONS",
    )
    parser.add_argument(
        "--include-paraphrase",
        action="store_true",
        help=(
            "Also run the differently-worded restatements in PARAPHRASE_CONDITIONS, for the "
            "goal-wording robustness check (does the pipeline change if the goal is reworded "
            "but means the same thing?)."
        ),
    )
    parser.add_argument(
        "--include-keyword-conflict",
        action="store_true",
        help=(
            "Also run KEYWORD_CONFLICT_CONDITIONS: goals that mention the keyword of a different goal but mean "
            "their base_condition. Scored against the TRUE intent's frozen criteria; separates keyword matching "
            "from reading intent."
        ),
    )
    parser.add_argument(
        "--include-constraint-conflict",
        action="store_true",
        help=(
            "Also run CONSTRAINT_CONFLICT_CONDITIONS: a primary goal plus a constraint that must not be violated. "
            "Scored on primary-goal improvement and on avoiding the secondary goal's unacceptable decisions."
        ),
    )
    parser.add_argument(
        "--supervisor-models",
        default=None,
        help=(
            "Comma-separated NVIDIA NIM model ids to run the supervisor LLM through, for the "
            "cross-model generalization ablation. Only affects decision_mode='llm' cells "
            "(deterministic/random never call a model, so are run once regardless). Default: "
            f"just AUTOML_SUPERVISOR_MODEL ({AUTOML_SUPERVISOR_MODEL}). Example: "
            f"--supervisor-models '{AUTOML_SUPERVISOR_MODEL},{AUTOML_SUPERVISOR_MODEL_ALT}'"
        ),
    )
    parser.add_argument("--max-workers", type=int, default=1, help="Parallel worker threads for running cells (default: 1, sequential)")
    parser.add_argument(
        "--cell-timeout-seconds", type=float, default=DEFAULT_CELL_TIMEOUT_SECONDS,
        help=(
            "Hard wall-clock ceiling for one cell's ENTIRE subprocess (default: "
            f"{DEFAULT_CELL_TIMEOUT_SECONDS:.0f}s). A cell that exceeds this is killed outright "
            "and recorded as a failed row instead of being allowed to run indefinitely — see "
            "run_once()'s docstring in this file for why this replaced the old in-process "
            "thread timeouts."
        ),
    )
    parser.add_argument(
        "--disable-tuning", action="store_true",
        help="Skip RandomizedSearchCV tuning for every cell (fixed hyperparameters instead) — "
             "for fast smoke-testing the harness itself before a full tuned run.",
    )
    parser.add_argument(
        "--smoke-test", action="store_true",
        help=(
            "Fast pre-flight of the REAL pipeline: 1 repeat, 'baseline' condition only, tuning OFF, "
            "fresh output file (default smoke_test_results.csv). A cell takes seconds-to-minutes instead "
            "of ~5 min. Pair with --ground-truth to get an automatic PASS/FAIL per cell. Example: "
            "--smoke-test --decision-modes llm,deterministic,random --ground-truth ground_truth.json"
        ),
    )
    parser.add_argument(
        "--ground-truth", default=None,
        help=(
            "Path to ground_truth.json (expected target / task / leak columns per dataset). When set, a "
            "correctness report (target, task, leakage caught, guard fixes) is printed after the run. "
            "See ground_truth.py. Also usable later via correctness_table.py."
        ),
    )
    parser.add_argument(
        "--goal-scoping", choices=["on", "off"], default="on",
        help="on: simplicity / training-cost goals narrow the candidate pool and tuning (AUTOML_GOAL_SCOPING). "
             "off: full pool for every goal. Run both arms to report the effect of scoping.",
    )
    parser.add_argument(
        "--seed-per-repeat", action="store_true",
        help="Use RANDOM_STATE+repeat_idx as the split/model seed for each repeat (default: one fixed seed, "
             "so repeats isolate LLM variance only).",
    )
    parser.add_argument(
        "--clone-deterministic-repeats", action="store_true",
        help=("decision_mode='deterministic' only: run repeat 1 for real and copy its row for repeats 2..N "
              "(is_cloned_repeat=True). Valid only with the default fixed seed; ignored with --seed-per-repeat. "
              "Cloned rows are NOT independent samples: the paper must report n=1 per deterministic cell."))
    parser.add_argument(
        "--tuning-profile", choices=["full", "fast"], default="full",
        help="fast: cap tuning at n_iter<=5, cv<=3 (AUTOML_FAST_N_ITER / AUTOML_FAST_CV). A changed protocol; "
             "report it. Default full = unchanged behaviour.")
    parser.add_argument("--out", default="control_experiment_results.csv")
    parser.add_argument(
        "--export-wording-sheet", default=None, metavar="PATH",
        help=("Write the blind wording-validation sheet (id + text, no condition names) to PATH and exit; runs nothing. "
              "Give each rater their own copy, then pass the filled files to analyze_control_experiment.py "
              "--wording-labels. Prints the validity rule."))
    parser.add_argument(
        "--resume", action="store_true",
        help=(
            "If --out already exists, skip any (dataset, condition, decision_mode, "
            "supervisor_model, repeat_idx) cell already present in it and only run what's "
            "missing. Combined with the incremental per-cell CSV writing below, this means a "
            "killed process / laptop sleep / crash never costs you more than the one cell that "
            "was in flight — rerun the exact same command with --resume and it picks up where "
            "it left off. NOTE: rows that already recorded an error are also treated as "
            "'completed' and skipped — to force-retry just those, delete their lines from --out "
            "first, then rerun with --resume."
        ),
    )
    parser.add_argument(
        "--retry-failed", action="store_true",
        help="Implies --resume, AND first removes rows that failed (errors set / no primary metric, e.g. a cell killed by the "
             "timeout) from --out so they are re-run. Plain --resume skips failed rows. A backup CSV is written first.",
    )
    parser.add_argument(
        "--allow-no-git", action="store_true",
        help="Dev/smoke runs only: allow starting without a git commit (git_commit would be blank in every row). "
             "Paper runs must start from a committed, clean tree.",
    )
    parser.add_argument(
        "--retry-report-errors", action="store_true",
        help="With --retry-failed: also re-run cells whose report LLM errored (report_llm_error set).",
    )
    args = parser.parse_args()
    if args.export_wording_sheet:
        _export_wording_sheet(Path(args.export_wording_sheet))
        return
    _prov = _provenance()
    print(f"[provenance] criteria {_prov['criteria_version'] or 'n/a'} ({_prov['criteria_hash'][:12] or 'n/a'}) | "
          f"wording tables {_stimuli_fingerprint()[:12]} | commit {_prov['git_commit'] or 'n/a'}", flush=True)
    if not _prov["git_commit"] and not args.allow_no_git:
        sys.exit("[STOP] git_commit would be blank in every row. Run `git init`, add a .gitignore (data/, result/, .env), "
                 "`git add -A && git commit -m \"freeze before paper run\"`, then relaunch. (--allow-no-git for dev runs.)")
    if _prov["git_commit"].endswith("+dirty") and not args.allow_no_git:
        print("[warn] tracked .py files differ from HEAD: rows will carry '+dirty'. Commit before the paper run.", flush=True)
    os.environ["AUTOML_GOAL_SCOPING"] = args.goal_scoping
    if args.seed_per_repeat:
        os.environ["AUTOML_SEED_PER_REPEAT"] = "1"
    if args.tuning_profile == "fast":
        os.environ["AUTOML_TUNING_PROFILE"] = "fast"   # inherited by every cell subprocess
    clone_det = bool(args.clone_deterministic_repeats and not args.seed_per_repeat)
    if args.clone_deterministic_repeats and args.seed_per_repeat:
        print("[warn] --clone-deterministic-repeats ignored: --seed-per-repeat makes repeats differ.", flush=True)

    if args.smoke_test:
        args.repeats = 1
        args.disable_tuning = True
        args.resume = False          # a smoke test is always a fresh file
        if args.out == "control_experiment_results.csv":
            args.out = "smoke_test_results.csv"
        print(f"[smoke-test] 1 repeat, baseline condition only, tuning OFF -> {args.out}", flush=True)

    datasets = _collect_datasets(args)
    decision_modes = [d.strip() for d in args.decision_modes.split(",") if d.strip()]
    for d in decision_modes:
        if d not in DECISION_MODES:
            raise SystemExit(f"Unknown decision mode '{d}'. Choose from {DECISION_MODES}.")

    supervisor_models = (
        [m.strip() for m in args.supervisor_models.split(",") if m.strip()]
        if args.supervisor_models
        else [AUTOML_SUPERVISOR_MODEL]
    )
    _families = {m.split("/")[0].lower() for m in supervisor_models}
    if len(supervisor_models) > 1 and len(_families) == 1:
        print(f"[warn] all --supervisor-models share one provider/family {sorted(_families)}; the "
              "cross-model ablation is not cross-model. Use a model from a different lab as the alt.")

    condition_matrix = _build_condition_matrix(
        args.include_adversarial, args.include_paraphrase,
        args.include_keyword_conflict, args.include_constraint_conflict,
    )
    if args.smoke_test:
        condition_matrix = {k: v for k, v in condition_matrix.items() if k == "baseline"}

    target_column_map: dict[str, str] = {}
    if args.target_column_map:
        for pair in args.target_column_map.split(","):
            if "=" not in pair:
                continue
            name, col = pair.split("=", 1)
            name, col = name.strip(), col.strip()
            if name and col:
                target_column_map[name] = col

    unmapped_names = {d.name for d in datasets} - set(target_column_map)
    if unmapped_names and not args.target_column and not args.allow_guessed_target:
        raise SystemExit(
            f"[error] no target column pinned for {sorted(unmapped_names)}. Guessed targets silently "
            f"invalidate the ablation (e.g. House_Price -> Num_Bedrooms). Pass --target-column-map "
            f"'file.csv=Column,...' or --target-column, or --allow-guessed-target to override."
        )
    if unmapped_names and not args.target_column:
        print(
            f"[warn] no --target-column-map entry (and no --target-column fallback) for "
            f"{len(unmapped_names)} dataset(s): {sorted(unmapped_names)}. These will rely on "
            f"the supervisor's own target_column guess — check target_resolution_method in "
            f"the output CSV for these rows before trusting target_column."
        )
    elif args.target_column and len(datasets) > 1 and not target_column_map:
        print(
            "[warn] --target-column was set with multiple datasets and no --target-column-map; "
            "it will be applied to every dataset, which is only correct if they share a "
            "target column name."
        )

    def _resolve_target_for(dataset_path: Path) -> str | None:
        return target_column_map.get(dataset_path.name, args.target_column)

    # supervisor_models only matters for decision_mode="llm" — deterministic
    # and random never call a model, so looping them across N models would
    # just produce N identical-in-expectation copies at N times the cost.
    # Each decision_mode gets the model list appropriate to it.
    jobs: list[tuple] = []
    for dataset_path in datasets:
        target_column_hint = _resolve_target_for(dataset_path)
        for condition_name, (user_goal, is_adversarial, base_condition) in condition_matrix.items():
            for decision_mode in decision_modes:
                models_for_mode = supervisor_models if decision_mode == "llm" else [None]
                for supervisor_model in models_for_mode:
                    for repeat_idx in range(1, args.repeats + 1):
                        jobs.append((
                            dataset_path, condition_name, user_goal, repeat_idx,
                            decision_mode, is_adversarial, supervisor_model, base_condition,
                            target_column_hint,
                        ))

    print(
        f"Built {len(jobs)} total cells: {len(datasets)} dataset(s) x "
        f"{len(condition_matrix)} condition(s) x {len(decision_modes)} decision_mode(s) x "
        f"{len(supervisor_models)} supervisor_model(s) (llm mode only) x "
        f"{args.repeats} repeat(s)"
    )

    out_path = Path(args.out)
    if args.retry_failed and not args.smoke_test and out_path.exists():
        _drop_failed_rows(out_path, args.retry_report_errors)
        args.resume = True

    def _cell_key_from_job(job: tuple) -> tuple:
        (dataset_path, condition_name, _user_goal, repeat_idx,
         decision_mode, _is_adversarial, supervisor_model, _base_condition,
         _target_column_hint) = job
        return (Path(dataset_path).name, condition_name, decision_mode, supervisor_model or "", repeat_idx)

    def _cell_key_from_row(row: dict) -> tuple:
        try:
            repeat_idx = int(row.get("repeat_idx"))
        except (TypeError, ValueError):
            repeat_idx = -1
        return (
            row.get("dataset") or "", row.get("condition") or "",
            row.get("decision_mode") or "", row.get("supervisor_model") or "", repeat_idx,
        )

    if args.resume and out_path.exists():
        with out_path.open("r", newline="", encoding="utf-8") as f:   # writer uses utf-8; was OS default (cp1252 on Windows)
            done_keys = {_cell_key_from_row(r) for r in csv.DictReader(f)}
        before = len(jobs)
        jobs = [j for j in jobs if _cell_key_from_job(j) not in done_keys]
        skipped = before - len(jobs)
        if skipped:
            print(f"[resume] {skipped} cell(s) already in {out_path} — skipping. "
                  f"{len(jobs)} cell(s) left to run.")
    elif args.resume:
        print(f"[resume] --out {out_path} doesn't exist yet — starting fresh (this is fine).")

    # ── Deterministic repeat cloning ────────────────────────────────────────
    # anchors: repeat-1 rows of deterministic cells (from this run or an earlier --resume run).
    def _anchor_key(dataset, condition, mode, model):
        return (dataset, condition, mode, model or "")

    anchors: dict[tuple, dict] = {}
    clone_jobs: list[tuple] = []
    if clone_det:
        if args.resume and out_path.exists():
            with out_path.open("r", newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if (r.get("decision_mode") == "deterministic" and str(r.get("repeat_idx")) == "1"
                            and not r.get("errors") and str(r.get("is_cloned_repeat")).lower() != "true"):
                        anchors[_anchor_key(r["dataset"], r["condition"], "deterministic", r.get("supervisor_model"))] = r
        clone_jobs = [j for j in jobs if j[4] == "deterministic" and j[3] > 1]
        jobs = [j for j in jobs if not (j[4] == "deterministic" and j[3] > 1)]
        print(f"[clone] {len(clone_jobs)} deterministic repeat(s) will be copied from repeat 1, not re-run.", flush=True)

    if not jobs and not clone_jobs:
        print("Nothing left to run — every cell is already in the output CSV.")
        return

    # Split the machine's cores across however many cells run concurrently,
    # so each subprocess's own config.TRAINING_CPU_CAP (min(4, cpu_count()))
    # doesn't get computed as if it had the whole machine to itself — see the
    # comment in run_once() above the AUTOML_CPU_CAP env override. Sequential
    # runs (--max-workers=1, the default) are unaffected: cpu_cap stays None
    # and each subprocess falls back to its own default exactly as before.
    per_worker_cpu_cap = None
    if args.max_workers > 1:
        total_cores = os.cpu_count() or 1
        per_worker_cpu_cap = max(1, total_cores // args.max_workers)
        print(
            f"[max-workers] {args.max_workers} parallel cells on {total_cores} cores -> "
            f"capping each cell's own internal parallelism to {per_worker_cpu_cap} thread(s) "
            f"(override with AUTOML_CPU_CAP if you know your workload better).",
            flush=True,
        )

    def _run_job(job) -> dict:
        (dataset_path, condition_name, user_goal, repeat_idx,
         decision_mode, is_adversarial, supervisor_model, base_condition,
         target_column_hint) = job
        model_tag = f" | {supervisor_model}" if supervisor_model else ""
        label = f"[{dataset_path.name} | {condition_name} | {decision_mode}{model_tag} #{repeat_idx}]"
        print(f"{label} running...", flush=True)
        def _attempt() -> dict:
            try:
                row = run_once(
                    str(dataset_path),
                    condition_name,
                    user_goal,
                    repeat_idx,
                    target_column_hint,
                    decision_mode,
                    is_adversarial,
                    supervisor_model=supervisor_model,
                    base_condition=base_condition,
                    enable_hyperparameter_tuning=not args.disable_tuning,
                    cell_timeout_seconds=args.cell_timeout_seconds,
                    cpu_cap=per_worker_cpu_cap,
                )
            except Exception as exc:  # noqa: BLE001 — we want the run to survive one bad cell
                row = {field: None for field in FIELDS}
                row.update({
                    "dataset": dataset_path.name,
                    "condition": condition_name,
                    "is_adversarial": is_adversarial,
                    "base_condition": base_condition,
                    "decision_mode": decision_mode,
                    "supervisor_model": supervisor_model,
                    "repeat_idx": repeat_idx,
                    "errors": str(exc),
                })
                try:
                    row.update(_provenance())
                    row["stimuli_hash"] = _goal_hash(user_goal)
                except Exception:  # noqa: BLE001 - provenance only
                    pass
            return row
        row = None
        for _attempt_no in range(1, KEY_RETRIES + 1):
            _KEY_LOCAL.key = None
            row = _attempt()
            _blocking, _anyk = _key_failure(row)
            _used = getattr(_KEY_LOCAL, "key", None)
            if _used and _anyk in ("rate", "quota"):
                _penalize_key(_used, _anyk)
            elif _used and _anyk is None:
                _reward_key(_used)
            if (_blocking is None or _blocking == "exhausted" or row.get("decision_mode") != "llm"
                    or _attempt_no == KEY_RETRIES):
                break
            print(f"{label} LLM call failed ({_blocking}); retrying on another key "
                  f"(attempt {_attempt_no + 1}/{KEY_RETRIES})", flush=True)
            if _blocking == "transient":
                time.sleep(30)
        print(
            f"    -> model={row.get('best_model')} "
            f"{row.get('primary_metric_name')}={row.get('primary_metric_value')} "
            f"n_features={row.get('n_features_used')} "
            f"sup_latency={row.get('supervisor_llm_latency_seconds')}",
            flush=True,
        )
        return row

    # ── Crash-safe incremental writing ──────────────────────────────────────
    # Every row is flushed + fsynced to disk the moment its cell finishes,
    # instead of being held in memory until the whole matrix completes. If
    # this process is killed, the laptop sleeps/loses power, or anything else
    # cuts the run short, everything up through the last completed cell is
    # already durably on disk — rerun with --resume to pick up the rest.
    file_exists_already = out_path.exists()
    write_mode = "a" if (args.resume and file_exists_already) else "w"
    write_lock = threading.Lock()
    file_fields = _align_header(out_path) if write_mode == "a" else list(FIELDS)
    # encoding="utf-8" is required, not optional: without it Python falls
    # back to the OS locale's preferred encoding (cp1252 on Windows), and
    # any em dash / curly quote / arrow in an LLM-generated field
    # (reasoning_summary, hard_corrections_summary, etc.) raises a
    # UnicodeEncodeError on writer.writerow() in _run_and_persist below —
    # which previously had no try/except, so that error killed the entire
    # batch (or the whole ThreadPoolExecutor.map call) instead of just that
    # one row.
    csv_file = out_path.open(write_mode, newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=file_fields, restval="", extrasaction="ignore")
    if write_mode == "w":
        writer.writeheader()
        csv_file.flush()
        os.fsync(csv_file.fileno())

    completed_this_run = 0

    def _run_and_persist(job) -> None:
        nonlocal completed_this_run
        row = _run_job(job)
        if (clone_det and row.get("decision_mode") == "deterministic" and str(row.get("repeat_idx")) == "1"
                and not row.get("errors")):
            anchors[_anchor_key(row.get("dataset"), row.get("condition"), "deterministic",
                                row.get("supervisor_model"))] = dict(row)
        with write_lock:
            try:
                writer.writerow(row)
                csv_file.flush()
                os.fsync(csv_file.fileno())
            except Exception as exc:  # noqa: BLE001 — one bad row shouldn't kill the whole matrix
                # _run_job() already catches per-job exceptions and returns a
                # fallback row with "errors" set — this except is only for a
                # failure in the WRITE itself (e.g. the encoding issue above,
                # or something json/csv genuinely can't stringify). Record
                # the write failure in place of the row's content rather than
                # losing the row (and, with ThreadPoolExecutor, potentially
                # every job still queued behind it) silently.
                print(f"  [warn] failed to write row for {row.get('dataset')}: {exc}", flush=True)
                fallback_row = {field: None for field in FIELDS}
                fallback_row.update({
                    "dataset": row.get("dataset"),
                    "condition": row.get("condition"),
                    "decision_mode": row.get("decision_mode"),
                    "repeat_idx": row.get("repeat_idx"),
                    "errors": f"row write failed: {exc}",
                })
                writer.writerow(fallback_row)
                csv_file.flush()
                os.fsync(csv_file.fileno())
            completed_this_run += 1

    try:
        if args.max_workers > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
                list(pool.map(_run_and_persist, jobs))
        else:
            for job in jobs:
                _run_and_persist(job)
        # Emit cloned deterministic repeats once every anchor (repeat 1) has finished.
        for job in clone_jobs:
            (dataset_path, condition_name, _g, repeat_idx, _m, is_adv, _sm, base_cond, _t) = job
            anchor = anchors.get(_anchor_key(dataset_path.name, condition_name, "deterministic", None))
            if anchor is None:
                print(f"  [clone] no successful repeat-1 anchor for {dataset_path.name} | {condition_name}; "
                      f"repeat {repeat_idx} NOT written (rerun with --retry-failed to retry the anchor).", flush=True)
                continue
            row = dict(anchor)
            row.update({"repeat_idx": repeat_idx, "is_cloned_repeat": True, "run_uuid": str(uuid.uuid4())})
            with write_lock:
                writer.writerow(row); csv_file.flush(); os.fsync(csv_file.fileno())
            completed_this_run += 1
    finally:
        csv_file.close()

    print(f"\nWrote {completed_this_run} new row(s) this run to {out_path.resolve()}"
          f"{' (appended, --resume)' if write_mode == 'a' else ''}")
    print("Next: python analyze_control_experiment.py --csv " + str(out_path))

    if args.ground_truth:
        try:
            import ground_truth as _gt
            n_bad = _gt.report(out_path, args.ground_truth)
            if args.smoke_test:
                print("\n[smoke-test] " + (
                    f"{n_bad} cell(s) FAILED - fix before the full batch." if n_bad
                    else "all cells matched ground truth - safe to launch the full batch."))
        except Exception as exc:  # noqa: BLE001 - the report must never lose the run's results
            print(f"[warn] ground-truth report failed: {exc}")


if __name__ == "__main__":
    # Hidden entrypoint used only when run_once() launches this file as a
    # cell's dedicated subprocess (see the module-level comment above
    # _run_worker_cell). Checked ahead of the normal argparse-based main()
    # since --run-worker-cell isn't one of main()'s defined arguments.
    if len(sys.argv) >= 3 and sys.argv[1] == "--run-worker-cell":
        _run_worker_cell(sys.argv[2])
    else:
        main()