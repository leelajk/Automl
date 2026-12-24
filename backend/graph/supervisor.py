from __future__ import annotations
from langchain_openai import ChatOpenAI
import concurrent.futures
import hashlib
import json
import logging
import os
import random
import re
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

import numpy as np
import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

from config import (
    AUTOML_SUPERVISOR_MAX_NEW_TOKENS,
    AUTOML_SUPERVISOR_MODEL,
    AUTOML_SUPERVISOR_TASK,
    AUTOML_SUPERVISOR_TEMPERATURE,
    AUTOML_SUPERVISOR_TIMEOUT,
    HF_TOKEN,
    PRIMARY_METRIC_BY_TASK,
    SUPPORTED_TASKS,
    TARGET_NAME_HINTS,
    find_name_hint_column,
)

# ── Single source of truth for "what metric does each task rank on by
# default" ─────────────────────────────────────────────────────────────────
# config.PRIMARY_METRIC_BY_TASK is the canonical declaration (e.g. "f1" for
# binary_classification). Two other places need to agree with it, and
# previously didn't:
#   1. _deterministic_fallback_decision()'s old `metrics_map` literal, which
#      hand-ordered "accuracy" first for binary_classification — silently
#      overriding config.py's f1 default on every fallback-mode run whose
#      goal didn't name a metric (select_primary_metric() in workflow.py
#      always prefers metrics_plan[0] over PRIMARY_METRIC_BY_TASK).
#   2. The training-plan LLM's system prompt (TRAINING_PROMPT below), which
#      only spelled out explicit defaults for multiclass/regression and said
#      nothing about binary_classification, so the LLM had no instruction
#      pointing it at f1 and tended to guess "accuracy" instead.
# Both are now derived from PRIMARY_METRIC_BY_TASK at import time, so they
# can't independently drift out of sync with it (or each other) again.

# "General usefulness" ordering for the metrics NOT named as each task's
# canonical default — this is the only hand-maintained ordering left; the
# canonical default itself always comes from config.py, not from here.
_METRICS_SECONDARY_ORDER_BY_TASK: Dict[str, List[str]] = {
    "binary_classification": ["accuracy", "precision", "recall", "f1", "roc_auc"],
    "multiclass_classification": ["accuracy", "precision", "recall", "f1_macro"],
    "multilabel_classification": ["precision", "recall", "f1_micro"],
    "regression": ["mae", "mse", "rmse", "r2"],
    "multioutput_regression": ["mae", "mse", "rmse", "r2"],
    "clustering": ["silhouette_score"],
    "anomaly_detection": ["precision", "recall", "f1"],
    "time_series_forecasting": ["mae", "rmse", "mape"],
    "recommendation": ["score"],
    "dimensionality_reduction": ["explained_variance"],
    "association_analysis": ["lift"],
}


def _metrics_order_with_canonical_default_first(task: str, order: List[str]) -> List[str]:
    default = PRIMARY_METRIC_BY_TASK.get(task)
    if not default or default not in order:
        return list(order)
    return [default] + [m for m in order if m != default]


METRICS_ORDER_BY_TASK: Dict[str, List[str]] = {
    task: _metrics_order_with_canonical_default_first(task, order)
    for task, order in _METRICS_SECONDARY_ORDER_BY_TASK.items()
}

# Human-readable "task: default metric" lines, built from the exact same
# PRIMARY_METRIC_BY_TASK constant, for the training-plan LLM prompt below —
# so the prompt text is generated from config.py rather than hand-copied
# into the prompt string (which is how it drifted out of sync before).
_METRIC_DEFAULTS_PROMPT_TEXT = "\n".join(
    f"  * {task}: {metric}" for task, metric in PRIMARY_METRIC_BY_TASK.items()
)

# ── Optional second-LLM (training planner) config ────────────────────────────
# Read defensively so this file keeps working even if config.py hasn't been
# updated yet. Add the real values to config.py when ready — env vars are
# just a safety net. GROQ_API_KEY is only needed by the legacy
# build_training_llm_groq() rollback path — the default build_training_llm()
# now runs on NVIDIA_API_KEY/NVIDIA_BASE_URL below, same as the supervisor
# and report LLMs.
try:
    from config import GROQ_API_KEY  # type: ignore
except Exception:
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

try:
    from config import AUTOML_SUPERVISOR_MODEL_ALT  # type: ignore
except Exception:
    AUTOML_SUPERVISOR_MODEL_ALT = os.environ.get("AUTOML_SUPERVISOR_MODEL_ALT")

try:
    from config import AUTOML_TRAINING_MODEL  # type: ignore
except Exception:
    # Default changed from a Groq model id ("llama-3.3-70b-versatile") to an
    # NVIDIA NIM model id — see build_training_llm()'s docstring. "meta/
    # llama-3.1-70b-instruct" was retired from NVIDIA's catalog (404s); the
    # current 70B-class id is "meta/llama-3.3-70b-instruct". If your
    # config.py still has the old Groq default, update it there too.
    AUTOML_TRAINING_MODEL = os.environ.get("AUTOML_TRAINING_MODEL", "meta/llama-3.3-70b-instruct")

try:
    from config import AUTOML_TRAINING_TEMPERATURE  # type: ignore
except Exception:
    AUTOML_TRAINING_TEMPERATURE = float(os.environ.get("AUTOML_TRAINING_TEMPERATURE", "0.1"))

try:
    from config import AUTOML_TRAINING_TIMEOUT  # type: ignore
except Exception:
    # Mirrors AUTOML_REPORT_TIMEOUT's pattern — request timeout in seconds
    # for the training-plan LLM call, passed into ChatOpenAI(...). Groq's
    # ChatGroq client had no equivalent explicit timeout wired up here
    # before; NIM's ChatOpenAI client needs one so a slow/hung call can't
    # block a training-blocking call site indefinitely.
    AUTOML_TRAINING_TIMEOUT = int(os.environ.get("AUTOML_TRAINING_TIMEOUT", "30"))

# ── NVIDIA Build (NIM) config — same defensive read pattern as Groq above ────
try:
    from config import NVIDIA_API_KEY  # type: ignore
except Exception:
    NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY")

try:
    from config import NVIDIA_BASE_URL  # type: ignore
except Exception:
    NVIDIA_BASE_URL = os.environ.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")

try:
    from config import AUTOML_REPORT_MODEL  # type: ignore
except Exception:
    AUTOML_REPORT_MODEL = os.environ.get("AUTOML_REPORT_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")

try:
    from config import AUTOML_REPORT_TEMPERATURE  # type: ignore
except Exception:
    AUTOML_REPORT_TEMPERATURE = float(os.environ.get("AUTOML_REPORT_TEMPERATURE", "0.3"))

try:
    from config import AUTOML_REPORT_TIMEOUT  # type: ignore
except Exception:
    AUTOML_REPORT_TIMEOUT = int(os.environ.get("AUTOML_REPORT_TIMEOUT", "75"))

# Log resolved model ids at import time. A stale .env value (e.g. a
# leftover Groq-style id like "llama-3.3-70b-versatile" after the training
# LLM was moved to NVIDIA NIM) silently overrides config.py's default via
# os.getenv() precedence — the code can be "fixed" and still 404 on every
# call. This makes that visible in the log before any batch burns time on it.
logger.info(
    "Resolved LLM config — supervisor_model=%r training_model=%r report_model=%r base_url=%r",
    AUTOML_SUPERVISOR_MODEL, AUTOML_TRAINING_MODEL, AUTOML_REPORT_MODEL, NVIDIA_BASE_URL,
)

try:
    from config import DATA_DIR  # type: ignore
except Exception:
    DATA_DIR = Path(os.environ.get("AUTOML_DATA_DIR", "./data"))

# ── Training-plan LLM disk cache ─────────────────────────────────────────────
# See _run_training_plan_llm() below for why this exists (Groq free-tier
# rate limits) and why it's disk-based rather than an in-memory dict
# (control_experiment.py runs each repeat in its own subprocess).
TRAINING_PLAN_CACHE_DIR = Path(DATA_DIR) / "llm_cache" / "training_plan"
TRAINING_PLAN_CACHE_TTL_SECONDS = int(os.environ.get("AUTOML_TRAINING_PLAN_CACHE_TTL_SECONDS", str(24 * 3600)))


# ── Allowed values for the new, more granular decisions ──────────────────────
NUMERIC_IMPUTATION_STRATEGIES = {"median", "mean", "knn", "constant"}
CATEGORICAL_IMPUTATION_STRATEGIES = {"most_frequent", "constant"}
DUPLICATE_STRATEGIES = {"drop_duplicates", "keep"}
OUTLIER_STRATEGIES = {"clip_iqr", "clip_zscore", "remove_iqr", "none"}
ENCODING_TYPES = {"onehot", "ordinal", "frequency", "none"}
SCALING_METHODS = {"standard", "minmax", "robust", "none"}
IMBALANCE_STRATEGIES = {"class_weight_balanced", "oversample", "none"}
# Deterministic fallback: weight classes only when smallest/largest class-count ratio is below this.
IMBALANCE_RATIO_THRESHOLD = float(os.environ.get("AUTOML_IMBALANCE_RATIO", "0.5"))
FEATURE_SELECTION_METHODS = {"variance_threshold", "select_k_best", "none"}
CV_STRATEGIES = {"train_test_split", "kfold", "stratified_kfold", "time_series_split"}

# The full, task-appropriate candidate model family list. This is the
# canonical set of families trained in Auto mode — deliberately NOT
# influenced by user_goal wording (e.g. "prioritize simplicity") so that a
# goal phrased around simplicity/interpretability never narrows which
# models get *trained*. The goal still matters — it's used afterward to
# explain the trade-off between the best-performing model and the model
# that best matches the stated goal (see generate_goal_satisfaction_report
# in model_recommender.py) — but it never gates the candidate pool itself,
# so "prioritize simplicity" can't accidentally mean "never try Gradient
# Boosting" and silently leave accuracy on the table.
TASK_MODEL_FAMILIES: Dict[str, List[str]] = {
    "binary_classification": ["linear_models", "tree_models", "kernel_models", "neural_models"],
    "multiclass_classification": ["linear_models", "tree_models", "kernel_models", "neural_models"],
    "multilabel_classification": ["linear_models", "tree_models"],
    "regression": ["linear_models", "tree_models", "kernel_models", "neural_models"],
    "multioutput_regression": ["linear_models", "tree_models"],
    "clustering": ["cluster_models"],
    "anomaly_detection": ["anomaly_models"],
    "time_series_forecasting": ["time_series_models", "tree_models"],
    "recommendation": ["recommender_models"],
    "dimensionality_reduction": ["reduction_models"],
    "association_analysis": ["association_models"],
}


_SUPERVISOR_PROMPT_LEGACY = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are the supervisor of a production-style AutoML platform.

Rules:
- You do NOT execute machine learning code.
- You only decide workflow directions.
- Return ONLY valid JSON.
- Do not include markdown, prose outside JSON, or code fences.

Your job:
- infer the most likely ML task
- respect manual mode if the user selected a task
- identify the probable target column
- choose preprocessing, feature engineering, dimensionality reduction, model families, and evaluation metrics
- decide fine-grained preprocessing strategy: missing values, duplicates, outliers, encoding,
  scaling, normalization, class imbalance handling, feature interactions/polynomial features,
  and feature selection
- decide the next workflow node

Target column identification:
- The human message includes a "Target candidate ranking" list: every column
  scored purely on STRUCTURE (dtype, cardinality, how unique/ID-like it looks),
  independent of what it's named or what the goal says. Treat it as one input
  signal, not the answer — it knows nothing about semantics or the user's goal.
- Weigh it alongside the goal text and sample-row semantics. If the goal or
  column names/sample values clearly point to a different column than the
  top-ranked one, follow that instead and say so in reasoning_summary.
- If nothing else disambiguates (goal text names no column, no column name
  matches a common label word), default to the top-ranked candidate rather
  than picking among low-ranked columns (near-unique/ID-like columns are
  almost never the label) — this is what keeps repeated runs on the same
  dataset/goal from landing on a different target column each time.
- If several columns are plausible labels for genuinely different tasks
  (e.g. a binary event column vs. a numeric severity column vs. a
  categorical alert-level column, with nothing pointing to one over the
  others), say so explicitly in decision_confidence_reason rather than
  picking silently — a low decision_confidence here is the honest answer,
  not a discouraged one.

Return exactly this JSON shape:
{{
  "suggested_task": "",
  "task_probabilities": {{
    "binary_classification": 0.0,
    "multiclass_classification": 0.0,
    "multilabel_classification": 0.0,
    "regression": 0.0,
    "multioutput_regression": 0.0,
    "clustering": 0.0,
    "anomaly_detection": 0.0,
    "time_series_forecasting": 0.0,
    "recommendation": 0.0,
    "dimensionality_reduction": 0.0,
    "association_analysis": 0.0
  }},
  "final_selected_task": "",
  "manual_override_respected": true,
  "target_column": null,
  "time_column": null,
  "preprocessing": [],
  "feature_engineering": [],
  "dimensionality_reduction": [],
  "model_families": [],
  "metrics": [],
  "missing_value_strategy": {{"numeric": "median", "categorical": "most_frequent"}},
  "duplicate_handling": "keep",
  "outlier_strategy": "clip_iqr",
  "encoding_type": "onehot",
  "scaling_method": "standard",
  "normalization": false,
  "imbalance_handling": "none",
  "feature_interactions": false,
  "polynomial_features": {{"enabled": false, "degree": 2}},
  "feature_selection": {{"enabled": false, "method": "select_k_best", "k": 20}},
  "cross_validation_strategy": "train_test_split",
  "cv_folds": 5,
  "next_node": "choose_preprocessing",
  "reasoning_summary": "",
  "decision_confidence": 100,
  "decision_confidence_reason": ""
}}

Rules for the new fields:
- "missing_value_strategy.numeric" is one of: median, mean, knn, constant
- "missing_value_strategy.categorical" is one of: most_frequent, constant
- "duplicate_handling" is one of: drop_duplicates, keep. Default to "keep"
  even when duplicate rows exist — train/test leakage from them is handled
  separately at split time (group-aware splitting), so dropping only
  destroys real data and risks skewing the class balance toward whatever
  class the duplicated pattern belongs to. Only choose "drop_duplicates"
  when the user's goal explicitly asks for duplicate rows to be removed.
- "outlier_strategy" is one of: clip_iqr, clip_zscore, remove_iqr, none
- "encoding_type" is one of: onehot, ordinal, frequency (use ordinal/frequency for high-cardinality categoricals)
- "scaling_method" is one of: standard, minmax, robust, none (use robust when outliers are heavy)
- "imbalance_handling" is one of: class_weight_balanced, oversample, none (only relevant for classification)
- "feature_selection.method" is one of: variance_threshold, select_k_best, none
- "cross_validation_strategy" is one of: train_test_split, kfold, stratified_kfold, time_series_split
  (use stratified_kfold for classification with small data, time_series_split when a time column exists)

Decision confidence requirement:
- "decision_confidence" is an integer 0-100: YOUR OWN estimate of how confident
  you are that this overall decision (task + preprocessing + model families) is
  the right call for this specific dataset and goal — not a restatement of
  task_probabilities, and not the eventual model's accuracy (you have no way to
  know that yet).
- Score it high (85-100) when the dataset properties point clearly to one
  reasonable set of choices — e.g. an unambiguous target column, a task that's
  obviously implied by the data shape, no unusual imbalance/outlier ambiguity.
- Score it low (below 60) when multiple reasonable strategies could apply and
  you're genuinely picking one among plausible alternatives — e.g. an
  ambiguous target column, borderline class imbalance, a dataset that could
  reasonably be framed as more than one task.
- "decision_confidence_reason" is ONE sentence stating the specific ambiguity
  (or lack of it) that drove the score — e.g. "Dataset characteristics support
  multiple reasonable preprocessing strategies given the borderline class
  imbalance (18% minority class)." Do not just restate the number in words.

Reasoning summary requirement:
- "reasoning_summary" must justify each non-default preprocessing/model
  decision by explicitly naming the dataset property that drove it, using
  concrete language, e.g.:
  - if outlier_strategy != "none": mention "outliers" or "extreme values"
    and roughly how prevalent they are
  - if missing_value_strategy differs from the default: mention "missing
    values" and roughly what fraction is missing
  - if imbalance_handling != "none": mention "class imbalance" and the
    approximate minority-class proportion
  - if encoding_type is "ordinal" or "frequency": mention "high
    cardinality" and roughly how many categories
  - if duplicate_handling == "drop_duplicates": mention "duplicate rows"
    and roughly how many were found
  - if scaling_method == "robust": mention "robust scaling" and why
    (heavy outliers)
- Do not just state the decision — state the data evidence for it, in
  plain language, in 2-4 sentences.
            """.strip(),
        ),
        (
            "human",
            """
User mode: {mode}
Manual task selection: {manual_task}
Target hint: {target_column_hint}
Time column hint: {time_column_hint}
User goal: {user_goal}

Dataset profile:
{profile}

Target candidate ranking (structural signal only — see system prompt):
{target_candidate_ranking}

Schema:
{schema}

Sample rows:
{sample_rows}
            """.strip(),
        ),
    ]
)


# ── Prompt variant: "neutral" (default) vs "legacy" ──────────────────────────
# WHY: the legacy JSON-shape template came pre-filled with concrete values (outlier_strategy "clip_iqr",
# scaling "standard", encoding "onehot", ...). In the quick regression run the supervisor LLM returned exactly those
# values in 100/100 (outlier, scaling) and 98/100 (encoding) runs, whatever the dataset or goal, so those fields
# measured template anchoring, not decision-making. It also told the model to justify only "non-default" choices,
# which rewards keeping the pre-filled value.
# "neutral" changes ONLY: (a) every pre-filled value in the JSON shape becomes a placeholder listing the allowed
# options, (b) neutral one-line descriptions of what each field does (benefits AND costs; no mapping from any goal
# to any value), (c) "justify every decision" instead of "justify non-default decisions". The training-plan prompt
# gets the same placeholder treatment for imbalance_handling / cross_validation_strategy / cv_folds.
# Select with AUTOML_PROMPT_VARIANT=legacy|neutral. The variant is written into supervisor_raw_response
# ("[model|prompt=neutral] {...}") so every CSV row records which prompt produced it. If the prompt text above is
# edited so an edit below no longer matches, import FAILS LOUDLY on purpose (a paper run must never silently use
# the wrong prompt).
SUPERVISOR_PROMPT_VARIANT = os.environ.get("AUTOML_PROMPT_VARIANT", "neutral").strip().lower()
if SUPERVISOR_PROMPT_VARIANT not in {"neutral", "legacy"}:
    raise RuntimeError(f"AUTOML_PROMPT_VARIANT must be 'neutral' or 'legacy', got {SUPERVISOR_PROMPT_VARIANT!r}")


def _apply_prompt_edits(text: str, edits, *, label: str) -> str:
    for old, new in edits:
        n = text.count(old)
        if n != 1:
            raise RuntimeError(
                f"neutral prompt edit for {label} matched {n} time(s), expected exactly 1: {old[:80]!r}"
            )
        text = text.replace(old, new)
    return text


_NEUTRAL_FIELD_NOTES = """Notes on the engineering / preprocessing fields (descriptions only; no value is preferred - choose each one from the dataset profile and the goal text):
- "outlier_strategy": clip_iqr / clip_zscore cap extreme values in place and keep every row; remove_iqr drops rows outside the IQR fences (fewer rows); none leaves the data untouched.
- "scaling_method": standard centres and scales to unit variance; minmax rescales to [0, 1]; robust uses the median/IQR and is less affected by outliers; none leaves features unscaled (tree models are scale-invariant).
- "feature_interactions" adds pairwise products of numeric features; "polynomial_features" adds squared (degree 2) or cubed (degree 3) terms and products. Both can capture non-linear structure a linear model would miss, and both increase the number of columns, the fitting cost and the risk of overfitting.
- "feature_selection" keeps a subset of columns: variance_threshold drops near-constant columns, select_k_best keeps the k columns most associated with the target ("k" = number of columns kept).
- "cross_validation_strategy": train_test_split is a single hold-out split; kfold / stratified_kfold repeat the evaluation over several folds (slower, lower-variance estimate).

"""

# v3: neutral description of the imbalance decision (no goal->value mapping, no threshold). Without it the prompts never
# said what the profile's "class_balance" is or what the three strategies cost. AUTOML_IMBALANCE_NOTE=0 restores the old prompt.
_IMBALANCE_NOTE_ON = os.environ.get("AUTOML_IMBALANCE_NOTE", "1").strip().lower() not in {"0", "false", "no", "off"}
_IMBALANCE_NOTE = (
    '- "imbalance_handling": class_weight_balanced re-weights the training loss inversely to class frequency; '
    'oversample duplicates minority-class rows inside each training fold (larger training set, slower fits); '
    'none leaves the class distribution unchanged. The profile\'s "class_balance" maps each low-cardinality column to '
    'its smallest/largest class-count ratio (1.0 = perfectly balanced, 0.1 = the smallest class is a tenth of the '
    'largest); the entry for the target column describes how balanced this dataset is.'
)
if _IMBALANCE_NOTE_ON:
    _NEUTRAL_FIELD_NOTES = _NEUTRAL_FIELD_NOTES.rstrip("\n") + "\n" + _IMBALANCE_NOTE + "\n\n"

_NEUTRAL_SUPERVISOR_EDITS = [
    ('"outlier_strategy": "clip_iqr",', '"outlier_strategy": "<one of: clip_iqr | clip_zscore | remove_iqr | none>",'),
    ('"encoding_type": "onehot",', '"encoding_type": "<one of: onehot | ordinal | frequency>",'),
    ('"scaling_method": "standard",', '"scaling_method": "<one of: standard | minmax | robust | none>",'),
    ('"duplicate_handling": "keep",', '"duplicate_handling": "<one of: drop_duplicates | keep>",'),
    ('"imbalance_handling": "none",', '"imbalance_handling": "<one of: class_weight_balanced | oversample | none>",'),
    ('"normalization": false,', '"normalization": <true | false>,'),
    ('"feature_interactions": false,', '"feature_interactions": <true | false>,'),
    ('"missing_value_strategy": {{"numeric": "median", "categorical": "most_frequent"}},',
     '"missing_value_strategy": {{"numeric": "<one of: median | mean | knn | constant>", "categorical": "<one of: most_frequent | constant>"}},'),
    ('"polynomial_features": {{"enabled": false, "degree": 2}},',
     '"polynomial_features": {{"enabled": <true | false>, "degree": <2 or 3>}},'),
    ('"feature_selection": {{"enabled": false, "method": "select_k_best", "k": 20}},',
     '"feature_selection": {{"enabled": <true | false>, "method": "<one of: variance_threshold | select_k_best | none>", "k": <integer>}},'),
    ('"cross_validation_strategy": "train_test_split",',
     '"cross_validation_strategy": "<one of: train_test_split | kfold | stratified_kfold | time_series_split>",'),
    ('"cv_folds": 5,', '"cv_folds": <integer 2-10>,'),
    ('"decision_confidence": 100,', '"decision_confidence": <integer 0-100>,'),
    ('\nDecision confidence requirement:', '\n' + _NEUTRAL_FIELD_NOTES + 'Decision confidence requirement:'),
    ('must justify each non-default preprocessing/model\n  decision by explicitly naming',
     'must justify EVERY preprocessing/model decision (including a\n  decision to leave a step off or to keep a common setting) by explicitly naming'),
    ('if missing_value_strategy differs from the default:', 'if missing_value_strategy is not median/most_frequent:'),
]

_NEUTRAL_TRAINING_EDITS = [
    ('"imbalance_handling": "none",', '"imbalance_handling": "<one of: class_weight_balanced | oversample | none>",'),
    ('"cross_validation_strategy": "train_test_split",',
     '"cross_validation_strategy": "<one of: train_test_split | kfold | stratified_kfold | time_series_split>",'),
    ('"cv_folds": 5,', '"cv_folds": <integer 2-10>,'),
]
if _IMBALANCE_NOTE_ON:
    _NEUTRAL_TRAINING_EDITS.append((
        '- "imbalance_handling" is one of: class_weight_balanced, oversample, none.',
        '- "imbalance_handling" is one of: class_weight_balanced, oversample, none.\n  ' + _IMBALANCE_NOTE[2:],
    ))

if SUPERVISOR_PROMPT_VARIANT == "legacy":
    SUPERVISOR_PROMPT = _SUPERVISOR_PROMPT_LEGACY
else:
    SUPERVISOR_PROMPT = ChatPromptTemplate.from_messages(
        [
            ("system", _apply_prompt_edits(
                _SUPERVISOR_PROMPT_LEGACY.messages[0].prompt.template, _NEUTRAL_SUPERVISOR_EDITS, label="supervisor")),
            _SUPERVISOR_PROMPT_LEGACY.messages[1],
        ]
    )
logger.info("Supervisor prompt variant: %s", SUPERVISOR_PROMPT_VARIANT)


def _coerce_bool(value: Any) -> Optional[bool]:
    """True/False for a real bool or an unambiguous 'true'/'false'/'yes'/'no'/0/1; None for anything else
    (None, a placeholder echo like '<true | false>', free text). bool('false') is True in Python, which silently
    turned a string answer into the opposite decision."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        t = value.strip().lower()
        if t in {"true", "yes", "1"}:
            return True
        if t in {"false", "no", "0"}:
            return False
    return None


def _bool_or(value: Any, fallback_value: Any) -> bool:
    """The LLM's boolean if it gave a usable one, otherwise the fallback's (never an accidental True/False)."""
    c = _coerce_bool(value)
    return bool(fallback_value) if c is None else c


def _undecided_fields(parsed: Any) -> List[str]:
    """Fields where the supervisor's JSON held no usable value (missing / null / placeholder echo / outside the
    allowed set), so normalize_supervisor_decision() silently substituted the deterministic heuristic's value.
    Listed in the supervisor_raw_response tag so a reviewer can see how often a 'decision' was really the fallback's."""
    if not isinstance(parsed, dict):
        return []
    out: List[str] = []
    cats = {
        "outlier_strategy": OUTLIER_STRATEGIES, "encoding_type": ENCODING_TYPES, "scaling_method": SCALING_METHODS,
        "imbalance_handling": IMBALANCE_STRATEGIES, "duplicate_handling": DUPLICATE_STRATEGIES,
        "cross_validation_strategy": CV_STRATEGIES,
    }
    for key, allowed in cats.items():
        if str(parsed.get(key, "")).strip().lower() not in allowed:
            out.append(key)
    mvs = parsed.get("missing_value_strategy") if isinstance(parsed.get("missing_value_strategy"), dict) else {}
    if str(mvs.get("numeric", "")).strip().lower() not in NUMERIC_IMPUTATION_STRATEGIES:
        out.append("missing_value_strategy.numeric")
    if str(mvs.get("categorical", "")).strip().lower() not in CATEGORICAL_IMPUTATION_STRATEGIES:
        out.append("missing_value_strategy.categorical")
    poly = parsed.get("polynomial_features") if isinstance(parsed.get("polynomial_features"), dict) else {}
    fsel = parsed.get("feature_selection") if isinstance(parsed.get("feature_selection"), dict) else {}
    for name, val in (("normalization", parsed.get("normalization")), ("feature_interactions", parsed.get("feature_interactions")),
                      ("polynomial_features.enabled", poly.get("enabled")), ("feature_selection.enabled", fsel.get("enabled"))):
        if _coerce_bool(val) is None:
            out.append(name)
    if str(fsel.get("method", "")).strip().lower() not in FEATURE_SELECTION_METHODS:
        out.append("feature_selection.method")
    return out



# ── Second LLM: training planner (mirrors the flowchart's "Training plan" branch) ─
# The "standard default" line below is filled in from _METRIC_DEFAULTS_PROMPT_TEXT
# (derived from config.PRIMARY_METRIC_BY_TASK, see above) via plain string
# .replace() rather than an f-string — an f-string would also collapse the
# "{{"/"}}" literal-brace escapes the JSON example below needs for
# ChatPromptTemplate, which we don't want to touch.
_TRAINING_PROMPT_SYSTEM_TEXT = """
You are the training-strategy planner of a production-style AutoML platform.
A separate supervisor LLM has already decided the ML task and preprocessing plan.
Your ONLY job is to decide the training-time strategy:
- which model families to try
- which evaluation metrics matter most
- how to handle class imbalance (if classification)
- which cross-validation strategy to use, and how many folds

Return ONLY valid JSON, no markdown, no prose outside the JSON.

Return exactly this JSON shape:
{{
  "model_families": [],
  "metrics": [],
  "imbalance_handling": "none",
  "cross_validation_strategy": "train_test_split",
  "cv_folds": 5,
  "reasoning_summary": ""
}}

Rules:
- "model_families" choose from: linear_models, tree_models, kernel_models, neural_models,
  cluster_models, anomaly_models, time_series_models, recommender_models, reduction_models,
  association_models — pick the ones best suited to the task and dataset size.
- "imbalance_handling" is one of: class_weight_balanced, oversample, none.
- "cross_validation_strategy" is one of: train_test_split, kfold, stratified_kfold, time_series_split.
- "metrics" MUST be ordered by priority, most important FIRST. This is not
  cosmetic — the first metric in this list is what the pipeline actually
  ranks candidate models on, tunes hyperparameters for, and reports as the
  winner. If the user goal names or clearly implies a metric (e.g. "maximize
  recall", "catch as many positive cases as possible" -> recall; "minimize
  false positives" -> precision; "best overall accuracy" -> accuracy), put
  that metric first even if it wouldn't normally be the task's default
  metric. If the goal doesn't point to a specific metric, put that task's
  own standard default first — this codebase's canonical default per task is:
__METRIC_DEFAULTS__
  and order the rest by general usefulness for the task.
""".strip().replace("__METRIC_DEFAULTS__", _METRIC_DEFAULTS_PROMPT_TEXT)

TRAINING_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", _TRAINING_PROMPT_SYSTEM_TEXT),
        (
            "human",
            """
Selected task: {final_selected_task}
Target column: {target_column}
Time column: {time_column}
User goal: {user_goal}

Dataset profile:
{profile}
            """.strip(),
        ),
    ]
)


if SUPERVISOR_PROMPT_VARIANT == "neutral":
    TRAINING_PROMPT = ChatPromptTemplate.from_messages(
        [
            ("system", _apply_prompt_edits(_TRAINING_PROMPT_SYSTEM_TEXT, _NEUTRAL_TRAINING_EDITS, label="training")),
            TRAINING_PROMPT.messages[1],
        ]
    )


def _nim_llm_kwargs(model_id: str, *, json_mode: bool) -> Dict[str, Any]:
    """Shared ChatOpenAI kwargs for every NIM-backed builder (FIX 5/6).

    - Nemotron models reason by default; that reasoning eats the token budget
      and the wall-clock timeout (this is what produced APITimeoutError on the
      training/report calls). Every builder now switches it off the same way.
    - max_retries=0: langchain-openai defaults to 2 hidden retries, so a
      "30s" timeout could really take ~90s. Retry policy lives in
      _run_training_plan_llm() / run_supervisor_decision() only.
    """
    kwargs: Dict[str, Any] = {"max_retries": 0}
    if "nemotron" in (model_id or "").lower():
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    if json_mode:
        kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
    return kwargs


def build_supervisor_llm(
    timeout: int = 25, model: Optional[str] = None, max_tokens: Optional[int] = None
) -> ChatOpenAI:
    """
    Supervisor LLM, served via NVIDIA Build's free OpenAI-compatible NIM
    endpoint. AUTOML_SUPERVISOR_MODEL must be an NVIDIA model id (e.g.
    "nvidia/nemotron-3-super-49b-a12b"), not a HuggingFace repo id.

    Replaces the old HuggingFaceEndpoint/ChatHuggingFace call, which had no
    built-in request timeout and could block on a cold/queued free-tier model
    for tens of minutes (see the ThreadPoolExecutor timeout wrapper around
    this call in run_supervisor_decision — still kept as a second line of
    defense). See build_supervisor_llm_hf() below to roll back.

    timeout: request timeout in seconds. Defaults to 25, mirroring
    SUPERVISOR_LLM_TIMEOUT_SECONDS in run_supervisor_decision (that call sits
    in the training-blocking critical path, so it needs to fail fast).
    Callers outside that critical path — e.g. the post-hoc /api/llm-reasoning
    endpoint in app.py — can pass a longer timeout since a slow response
    there just delays an optional insights panel, not the whole run.

    model: optional NVIDIA NIM model id override. When None (the default,
    used by every existing call site), behaviour is unchanged and
    AUTOML_SUPERVISOR_MODEL is used. Pass a different model id (e.g.
    AUTOML_SUPERVISOR_MODEL_ALT from config.py) to run the exact same
    decision pipeline through a second model for the cross-model
    generalization ablation — see run_supervisor_decision(supervisor_model=...)
    and --supervisor-models in control_experiment.py.

    max_tokens: optional override for AUTOML_SUPERVISOR_MAX_NEW_TOKENS. When
    None (default, used by the training-blocking call site), behaviour is
    unchanged. Reasoning-capable NIM models (e.g. nemotron-3-super) spend part
    of their token budget on an internal chain-of-thought before emitting the
    actual answer; on the default budget that thinking can consume the whole
    response and leave no room for the requested output, which surfaces
    downstream as a JSON-parse failure on a truncated/empty answer. Callers
    that need the full answer body (e.g. /api/llm-reasoning in app.py, which
    isn't in the training-blocking critical path) should pass a higher value.

    Nemotron-3 models (super/ultra) are reasoning-capable and default to
    reasoning ON, which is the actual root cause of the above — not just "the
    budget was too small". A bigger max_tokens only delays the failure to a
    bigger prompt; the model can still spend the ENTIRE budget thinking and
    emit zero characters of the actual JSON answer (see the 8700+ char
    all-reasoning, zero-JSON raw content logged in run_supervisor_decision's
    JSONDecodeError path). This call wants structured JSON, not visible
    chain-of-thought, so for nemotron models we disable reasoning outright via
    NIM's chat_template_kwargs extra_body switch instead of just hoping a
    bigger token budget outraces it. See:
    https://docs.nvidia.com/nim/large-language-models/latest/reasoning-model.html
    """
    if not NVIDIA_API_KEY:
        raise ValueError("Missing NVIDIA API key. Set NVIDIA_API_KEY in your environment or config.py.")

    resolved_model = model or AUTOML_SUPERVISOR_MODEL
    extra_kwargs: Dict[str, Any] = _nim_llm_kwargs(resolved_model, json_mode=True)

    # Force JSON-mode output via NIM's OpenAI-compatible response_format field.
    # Without this, "return only JSON" is a PROMPT instruction the model can
    # (and does) ignore under load — observed failures: a literal duplicate
    # key ('"suggested_task": "suggested_task": "regression"') from the
    # primary model, and completely unquoted YAML-ish text (no quotes around
    # any key or value) from the ALT fallback model, on the same cell, back
    # to back. enable_thinking=False stops the model from burning its token
    # budget on chain-of-thought; response_format stops it from drifting off
    # valid JSON syntax once it starts answering — two different failure
    # modes, two different fixes. Not all NIM-hosted models honor
    # response_format identically, but for OpenAI-compatible chat-completion
    # endpoints (which every model here goes through) it's a no-op at worst,
    # not a breaking one — safe to set unconditionally rather than only for
    # nemotron ids.
    return ChatOpenAI(
        model=resolved_model,
        base_url=NVIDIA_BASE_URL,
        api_key=NVIDIA_API_KEY,
        temperature=AUTOML_SUPERVISOR_TEMPERATURE,
        max_tokens=max_tokens or AUTOML_SUPERVISOR_MAX_NEW_TOKENS,
        timeout=timeout,
        **extra_kwargs,
    )


def build_supervisor_llm_hf() -> "ChatHuggingFace":
    """
    Legacy HuggingFace supervisor path — kept only for rollback. Not called
    anywhere by default. To use it again: set decision to call this instead
    of build_supervisor_llm() in run_supervisor_decision(), and make sure
    AUTOML_SUPERVISOR_MODEL is set back to a HF repo id (e.g.
    "Qwen/Qwen2.5-7B-Instruct") plus AUTOML_SUPERVISOR_TASK and HF_TOKEN.
    """
    if not HF_TOKEN:
        raise ValueError("Missing HF token. Set HF_TOKEN or HUGGINGFACEHUB_API_TOKEN in your environment.")

    endpoint = HuggingFaceEndpoint(
        repo_id=AUTOML_SUPERVISOR_MODEL,
        task=AUTOML_SUPERVISOR_TASK,
        max_new_tokens=AUTOML_SUPERVISOR_MAX_NEW_TOKENS,
        temperature=AUTOML_SUPERVISOR_TEMPERATURE,
        huggingfacehub_api_token=HF_TOKEN,
    )
    return ChatHuggingFace(llm=endpoint)


def build_report_llm(timeout: int = AUTOML_REPORT_TIMEOUT) -> ChatOpenAI:
    """
    Dedicated report-writing LLM, also served via NVIDIA Build, kept separate
    from build_supervisor_llm() and build_training_llm() so report prose can
    use a different (larger-context) model without touching task-inference
    or training-plan decisions. Used by generate_pipeline_explanation() in
    model_recommender.py.

    timeout: request timeout in seconds, passed straight into ChatOpenAI(...).
    Previously this had NO timeout at all, unlike build_supervisor_llm() —
    on AUTOML_REPORT_MODEL (a 550B model, larger/slower than the supervisor's
    8B/72B-class models) that meant a slow/hung call could only be stopped by
    the outer process kill, silently eating the whole remaining time budget
    of a run instead of falling back to heuristic_text like every other LLM
    call in this pipeline does. Defaults to AUTOML_REPORT_TIMEOUT
    (config.py). This alone is a second line of defense — the actual
    fast-fail guarantee is the ThreadPoolExecutor().result(timeout=...) wrap
    around llm.invoke() in generate_pipeline_explanation(), same pattern as
    run_supervisor_decision() uses for the supervisor call.
    """
    if not NVIDIA_API_KEY:
        raise ValueError("Missing NVIDIA API key. Set NVIDIA_API_KEY in your environment or config.py.")

    return ChatOpenAI(
        model=AUTOML_REPORT_MODEL,
        base_url=NVIDIA_BASE_URL,
        api_key=NVIDIA_API_KEY,
        temperature=AUTOML_REPORT_TEMPERATURE,
        max_tokens=2000,  # FIX 5: bound the response; free-form prose, no JSON mode
        timeout=timeout,
        **_nim_llm_kwargs(AUTOML_REPORT_MODEL, json_mode=False),
    )


def build_training_llm(
    timeout: int = AUTOML_TRAINING_TIMEOUT, model: Optional[str] = None
) -> ChatOpenAI:
    """
    Builds the second LLM used purely for the training-plan branch
    (model families / metrics / imbalance handling / CV strategy).

    Previously served via Groq's free-tier ChatGroq endpoint (see
    build_training_llm_groq() below for rollback) — that tier's 100k-
    tokens/day cap was routinely already exhausted before a control-
    experiment batch even started (see training_llm_error in past
    results: every call in the batch failed with the same
    RateLimitError, not a genuine per-call failure), and unlike a
    per-call timeout or the retry logic in _run_training_plan_llm(),
    a daily quota being spent has no in-run fix. Switched to NVIDIA
    Build's NIM endpoint instead — same provider already used
    reliably by build_supervisor_llm()/build_report_llm() with no
    rate-limit errors observed in the same batches. AUTOML_TRAINING_MODEL
    must now be an NVIDIA NIM model id (e.g. "meta/llama-3.1-70b-instruct"),
    not a Groq/HF repo id — update config.py if it's still set to a
    Groq-style name like "llama-3.3-70b-versatile".

    Falls back to raising — callers should catch and use the deterministic
    fallback, same pattern as the supervisor LLM.
    """
    if not NVIDIA_API_KEY:
        raise ValueError(
            "Missing NVIDIA API key. Set NVIDIA_API_KEY in your environment or config.py "
            "to enable the dedicated training-plan LLM."
        )

    # FIX 7: `model` lets the cross-model ablation pin the training-plan LLM to
    # the same model as the supervisor. None keeps today's behaviour.
    resolved_model = model or AUTOML_TRAINING_MODEL
    return ChatOpenAI(
        model=resolved_model,
        base_url=NVIDIA_BASE_URL,
        api_key=NVIDIA_API_KEY,
        temperature=AUTOML_TRAINING_TEMPERATURE,
        max_tokens=1500,  # FIX 5: was unset
        timeout=timeout,
        **_nim_llm_kwargs(resolved_model, json_mode=True),
    )


def build_training_llm_groq():
    """
    Legacy Groq training-plan LLM path — kept only for rollback. Not called
    anywhere by default; see build_training_llm()'s docstring for why this
    was replaced. To use it again: set decision to call this instead of
    build_training_llm() in _run_training_plan_llm(), and make sure
    AUTOML_TRAINING_MODEL is set back to a Groq model id (e.g.
    "llama-3.3-70b-versatile") plus GROQ_API_KEY.
    """
    if not GROQ_API_KEY:
        raise ValueError(
            "Missing Groq API key. Set GROQ_API_KEY in your environment or config.py "
            "to enable the dedicated training-plan LLM."
        )

    from langchain_groq import ChatGroq

    return ChatGroq(
        model=AUTOML_TRAINING_MODEL,
        temperature=AUTOML_TRAINING_TEMPERATURE,
        api_key=GROQ_API_KEY,
    )


def _json_only(text: str) -> str:
    # Reasoning models can inline <think>...</think> (sometimes unclosed) with braces inside.
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else text


def _extract_text_content(response: Any) -> str:
    """
    response.content is a plain string for most chat models, but reasoning
    models served through ChatOpenAI (e.g. nemotron-3-super-120b-a12b) return
    it as a list of content blocks instead, such as:
        [{"type": "reasoning", "reasoning": "..."}, {"type": "text", "text": "..."}]
    str()-ing that list gives Python's single-quoted repr, which _json_only's
    regex then grabs whole and hands to json.loads — which fails immediately
    on the single quotes ("Expecting property name enclosed in double quotes").
    This extracts just the actual answer text, skipping reasoning/thinking
    blocks, so callers always get a plain string to run _json_only+json.loads
    on, regardless of which content shape the model returned.
    """
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                block_type = block.get("type")
                if block_type in ("reasoning", "thinking"):
                    continue
                text = block.get("text") or block.get("content") or ""
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return str(content)


def _normalize_probabilities(probabilities: Dict[str, Any]) -> Dict[str, float]:
    normalized = {task: 0.0 for task in SUPPORTED_TASKS}
    for task, value in probabilities.items():
        if task in normalized:
            try:
                normalized[task] = float(value)
            except Exception:
                normalized[task] = 0.0

    total = sum(v for v in normalized.values() if v >= 0)
    if total <= 0:
        return normalized

    return {k: round(v / total, 4) for k, v in normalized.items()}


_ID_NAME_TOKENS_LOCAL = {"id", "uuid", "guid", "index", "row_number", "rownum"}


def _label_likeness_score(col_name: str, summary: Dict[str, Any], row_count: int) -> float:
    """Higher score = more plausible as a label/target column. Used only as
    the last-resort tiebreaker in _detect_target_from_schema when nothing
    matched a name hint or the goal text — replaces blindly picking
    columns[-1], which is just as likely to grab a continuous feature or an
    ID column as an actual label (see the breast-cancer.csv `diagnosis` case
    this was written for: last-resort landed on a continuous feature column
    and silently trained a regressor against it)."""
    semantic_type = summary.get("semantic_type", "unknown")
    unique_count = int(summary.get("unique_count", 0) or 0)
    unique_ratio = unique_count / max(row_count, 1) if row_count else 1.0

    if semantic_type in {"categorical", "bool"}:
        score = 10.0
    elif semantic_type == "numeric" and 0 < unique_count <= 10:
        score = 6.0
    elif semantic_type == "numeric":
        score = 1.0
    else:
        score = 0.5

    # Near-unique columns (IDs, free text, row numbers) look nothing like a
    # label regardless of dtype — penalize heavily.
    if unique_ratio > 0.9:
        score -= 8.0
    name_lower = str(col_name).lower().strip("_")
    if name_lower in _ID_NAME_TOKENS_LOCAL or name_lower.endswith("_id") or name_lower.endswith("id"):
        score -= 5.0
    return score


def _rank_target_candidates(
    schema: Dict[str, Any], profile: Optional[Dict[str, Any]], top_n: int = 8
) -> List[Dict[str, Any]]:
    """Rank every column by the same structural label-likeness heuristic
    _detect_target_from_schema's last-resort path already uses — but here
    the ranking is surfaced INTO the supervisor LLM's prompt (see
    "target_candidate_ranking" in run_supervisor_decision) instead of being
    computed only after the LLM has already answered.

    This exists because the LLM previously had to eyeball raw column
    names/dtypes/sample rows and guess which one is the label with no
    structural grounding — which is exactly what produced run-to-run
    flip-flopping (different target column picked across identical repeats)
    on datasets with several plausible label-like columns (e.g. a boolean
    "tsunami" column competing with numeric "sig"/"magnitude" and
    categorical "alert" columns, none of which the goal text names). Giving
    the LLM the same computed evidence a human analyst would use — dtype,
    cardinality, near-unique/ID penalties — is a hint, not an override: the
    LLM still makes the final call and can disagree with this ranking if the
    goal text or sample rows give it a better reason to.

    Returns the top `top_n` columns, highest score first, as
    {"column", "structural_label_likeness_score", "semantic_type",
    "unique_count", "unique_ratio"} — deliberately NOT including a
    canned "is_target" flag, since that would just move the flip-flopping
    from "which column" to "trust the hint or not" on the same shaky basis.
    """
    column_summaries = (profile or {}).get("column_summaries", {}) or schema or {}
    row_count = int((profile or {}).get("row_count", 0) or 0)
    if not column_summaries:
        return []

    scored = [
        (
            col,
            _label_likeness_score(col, summary, row_count),
            summary.get("semantic_type", "unknown"),
            int(summary.get("unique_count", 0) or 0),
        )
        for col, summary in column_summaries.items()
    ]
    scored.sort(key=lambda item: item[1], reverse=True)

    return [
        {
            "column": col,
            "structural_label_likeness_score": round(score, 2),
            "semantic_type": semantic_type,
            "unique_count": unique_count,
            "unique_ratio": round(unique_count / max(row_count, 1), 4) if row_count else None,
        }
        for col, score, semantic_type, unique_count in scored[:top_n]
    ]


def _detect_target_from_schema(
    schema: Dict[str, Any],
    target_hint: Optional[str] = None,
    user_goal: Optional[str] = None,
    profile: Optional[Dict[str, Any]] = None,
) -> tuple[Optional[str], str]:
    """Returns (target_column, detection_method). detection_method is one of
    "target_hint", "goal_text", "name_hint", or "last_resort_guess" — the
    last of these means no real signal was found at all, so callers that
    persist the decision should surface it rather than treat it like a
    confident detection (see target_detection_method in
    _deterministic_fallback_decision and resolve_target_column() in
    workflow.py)."""
    columns = list(schema.keys())

    if target_hint and target_hint in schema:
        return target_hint, "target_hint"

    lower_map = {str(col).lower(): col for col in columns}

    # Before falling back to the fixed TARGET_NAME_HINTS list (which only
    # covers a handful of common label names), check whether the user's own
    # goal text names one of the actual columns — e.g. "predict magnitude"
    # or "estimate SalePrice" directly identifies the target regardless of
    # what it's called. Longest-name-first so a specific column like
    # "sale_price" wins over a shorter unrelated match like "price" if both
    # happen to appear in the schema.
    if user_goal:
        goal_lower = str(user_goal).lower()
        for col_lower, col in sorted(lower_map.items(), key=lambda kv: -len(kv[0])):
            if col_lower and re.search(rf"\b{re.escape(col_lower)}\b", goal_lower):
                return col, "goal_text"

    hinted = find_name_hint_column(columns)
    if hinted:
        return hinted, "name_hint"

    if not columns:
        return None, "last_resort_guess"

    # Last resort: no name/goal signal at all. Score every column by how
    # label-like it looks (needs profile.column_summaries) and take the
    # best-scoring one, instead of blindly grabbing columns[-1]. Falls back
    # to columns[-1] itself if no profile was supplied.
    column_summaries = (profile or {}).get("column_summaries", {}) or {}
    if column_summaries:
        row_count = int((profile or {}).get("row_count", 0) or 0)
        best = max(
            columns,
            key=lambda c: _label_likeness_score(c, column_summaries.get(c, {}), row_count),
        )
        return best, "last_resort_guess"

    return columns[-1], "last_resort_guess"


def _looks_like_multilabel(series: pd.Series) -> bool:
    if series.dtype.kind not in {"O", "U", "S"}:
        return False
    sample = series.dropna().astype(str).head(30)
    if sample.empty:
        return False
    delimiters = sample.str.contains(r"[,;|]")
    return float(delimiters.mean()) >= 0.5


# Mirrors _RECALL_GOAL_KEYWORDS / _PRECISION_GOAL_KEYWORDS in
# graph/model_recommender.py — kept as a separate local copy (rather than
# importing model_recommender's private names) since this module's only job
# is deciding the plan, not explaining it after the fact. If you change one,
# change the other: keeping them in sync is what makes _recall_precision_goal_note's
# post-hoc "does the winner match the stated goal?" check in model_recommender.py
# meaningful — it's asserting that this reordering actually happened, not just
# describing a mismatch.
_GOAL_METRIC_KEYWORDS: Dict[str, tuple] = {
    "recall": ("recall", "false negative", "catch", "sensitivity"),
    "precision": ("precision", "false positive"),
    # Added: a goal that names accuracy ("highest possible predictive accuracy") used to fall through to the
    # task default (f1), so deterministic and random mode ranked/tuned on F1 while the LLM mode ranked on accuracy.
    # Listed LAST so a goal naming recall/precision still wins. Only fires for tasks whose metrics_plan has "accuracy".
    "accuracy": ("accuracy", "most accurate", "overall correct"),
}


def _reorder_metrics_for_goal(metrics_plan: List[str], user_goal: str) -> List[str]:
    """Move a goal-named metric (e.g. "recall" for a goal emphasizing
    catching positives) to the front of metrics_plan, if that metric is
    actually in the plan for this task. This list's first entry is what
    select_primary_metric()/candidate_sort_key()/_sklearn_scoring_for_task()
    in workflow.py use to decide which candidate wins and what tuning
    optimizes for — so this is the actual decision point for "does the
    stated goal change model selection", not just report text.
    """
    if not metrics_plan:
        return metrics_plan
    goal_lower = (user_goal or "").lower()
    for metric, keywords in _GOAL_METRIC_KEYWORDS.items():
        if metric in metrics_plan and any(k in goal_lower for k in keywords):
            return [metric] + [m for m in metrics_plan if m != metric]
    return metrics_plan


def _deterministic_fallback_decision(
    *,
    schema: Dict[str, Any],
    profile: Dict[str, Any],
    mode: str,
    manual_task: Optional[str],
    target_column_hint: Optional[str],
    time_column_hint: Optional[str],
    user_goal: str,
) -> Dict[str, Any]:
    target, target_detection_method = _detect_target_from_schema(
        schema, target_column_hint, user_goal=user_goal, profile=profile
    )
    time_column = time_column_hint if time_column_hint in schema else None
    task_probabilities = {task: 0.0 for task in SUPPORTED_TASKS}
    suggested_task = "clustering"

    row_count = int(profile.get("row_count", 0) or 0)
    column_summaries = profile.get("column_summaries", {})
    target_summary = column_summaries.get(target, {}) if target else {}

    if manual_task:
        suggested_task = manual_task
    elif target:
        dtype_group = target_summary.get("semantic_type", "unknown")
        unique_count = int(target_summary.get("unique_count", 0) or 0)

        if time_column and ("forecast" in user_goal.lower() or "time" in user_goal.lower()):
            suggested_task = "time_series_forecasting"
        elif target_summary.get("looks_multilabel", False):
            suggested_task = "multilabel_classification"
        elif dtype_group == "numeric":
            if 2 <= unique_count <= 10 and row_count > 0 and unique_count / max(row_count, 1) < 0.05:
                suggested_task = "multiclass_classification" if unique_count > 2 else "binary_classification"
            else:
                suggested_task = "regression"
        else:
            if unique_count <= 2:
                suggested_task = "binary_classification"
            else:
                suggested_task = "multiclass_classification"
    else:
        goal = user_goal.lower()
        if any(word in goal for word in ("anomaly", "fraud", "outlier")):
            suggested_task = "anomaly_detection"
        elif any(word in goal for word in ("reduce", "embedding", "visualize", "projection")):
            suggested_task = "dimensionality_reduction"
        else:
            suggested_task = "clustering"

    task_probabilities[suggested_task] = 1.0

    final_task = manual_task if mode == "manual" and manual_task else suggested_task

    # NOTE: this used to be a hand-ordered literal dict that silently
    # disagreed with config.PRIMARY_METRIC_BY_TASK — e.g. it put "accuracy"
    # first for binary_classification while config.py declared "f1" as that
    # task's canonical default. select_primary_metric() in workflow.py always
    # prefers metrics_plan[0] over PRIMARY_METRIC_BY_TASK, so that mismatch
    # meant config.py's declared default was dead for every run whose goal
    # didn't name a specific metric — it silently ranked on accuracy instead.
    # METRICS_ORDER_BY_TASK (module-level, below) is now built by taking this
    # same "general usefulness" ordering and moving PRIMARY_METRIC_BY_TASK's
    # value to the front, so config.py is the single source of truth for
    # "what does this task rank on by default" and this can't drift out of
    # sync with it again.
    metrics_map = METRICS_ORDER_BY_TASK

    has_categorical = any(
        summary.get("semantic_type") in {"categorical", "bool"}
        for summary in column_summaries.values()
    )
    any_missing = any(
        float(summary.get("missing_pct", 0) or 0) > 0
        for summary in column_summaries.values()
    )

    preprocessing = []
    if any_missing:
        preprocessing.append("impute_missing")
    if has_categorical:
        preprocessing.append("encode_categorical")
    preprocessing.append("scale_numeric")
    preprocessing.append("schema_alignment")
    if any(
        summary.get("semantic_type") == "datetime"
        for summary in column_summaries.values()
    ):
        preprocessing.append("date_feature_extraction")
    if any(
        summary.get("semantic_type") == "text"
        for summary in column_summaries.values()
    ):
        preprocessing.append("text_vectorization")

    feature_engineering = []
    if final_task in {"regression", "binary_classification", "multiclass_classification"}:
        feature_engineering.append("variance_filter")

    dimensionality_reduction = []
    high_dim = int(profile.get("estimated_high_dimensional_features", 0) or 0)
    if high_dim > 100:
        dimensionality_reduction.append("auto_reduce")

    # ── Fine-grained preprocessing strategy heuristics ───────────────────────
    outliers = profile.get("outliers", {}) or {}
    total_outliers = sum(int(v or 0) for v in outliers.values())
    outlier_heavy = total_outliers > max(5, int(0.02 * max(row_count, 1)))

    numeric_missing = any(
        summary.get("semantic_type") == "numeric" and float(summary.get("missing_pct", 0) or 0) > 0
        for summary in column_summaries.values()
    )
    knn_friendly = numeric_missing and 0 < row_count <= 20000

    max_categorical_cardinality = max(
        (int(s.get("unique_count", 0) or 0) for s in column_summaries.values()
         if s.get("semantic_type") in {"categorical", "bool"}),
        default=0,
    )

    # Missing values: KNN only for small-to-mid numeric-heavy datasets, else
    # median/most_frequent. Still populated even when any_missing is False —
    # the field is a valid default for the schema — but downstream reporting
    # should key off `any_missing` / the preprocessing plan, not assume this
    # strategy was actually applied.
    missing_value_strategy = {
        "numeric": "knn" if knn_friendly else "median",
        "categorical": "most_frequent",
    }

    # Duplicates: default to KEEP even when duplicates exist. Historically
    # this defaulted to drop_duplicates purely to avoid train/test leakage
    # from identical rows — but that traded away real data (and skewed the
    # class balance toward whatever class the duplicated pattern belongs
    # to) to solve a problem that's now solved directly at split time by
    # group_aware_train_test_split() (see workflow.py / dedup_utils.py),
    # which keeps every occurrence of a duplicate row on one side of the
    # split. Only drop when the user's own goal explicitly asks for it, or
    # when they've said duplicates were already handled upstream.
    goal_lower = (user_goal or "").lower()
    duplicates_already_handled = "duplicate" in goal_lower and any(
        phrase in goal_lower for phrase in ("already", "removed", "no duplicate", "handled")
    )
    user_requested_dedup = any(
        phrase in goal_lower
        for phrase in ("remove duplicate", "drop duplicate", "deduplicate", "de-duplicate", "dedupe")
    )
    if duplicates_already_handled:
        duplicate_handling = "keep"
    elif user_requested_dedup and int(profile.get("duplicate_rows", 0) or 0) > 0:
        duplicate_handling = "drop_duplicates"
    else:
        duplicate_handling = "keep"

    # Outliers: robust clipping when many outliers detected, otherwise light IQR clip.
    outlier_strategy = "clip_zscore" if outlier_heavy else ("clip_iqr" if total_outliers > 0 else "none")

    # Encoding: skip entirely if there are no categorical columns at all —
    # one-hot/ordinal/frequency encoding is meaningless (and misleading to
    # report) when every predictor is already numeric. (has_categorical was
    # already computed above, while building the preprocessing plan.)
    if not has_categorical:
        encoding_type = "none"
    elif max_categorical_cardinality > 30:
        encoding_type = "frequency"
    elif max_categorical_cardinality > 12:
        encoding_type = "ordinal"
    else:
        encoding_type = "onehot"

    # Scaling: only relevant if at least one candidate model family for this
    # task is actually scale-sensitive (linear/kernel/neural). Tree-only
    # families (e.g. clustering, anomaly_detection) get "none" instead of a
    # blanket "standard"/"robust" that nothing downstream would use.
    scale_sensitive_families = {"linear_models", "kernel_models", "neural_models"}
    task_families = TASK_MODEL_FAMILIES.get(final_task, [])
    if not any(fam in scale_sensitive_families for fam in task_families):
        scaling_method = "none"
    else:
        scaling_method = "robust" if outlier_heavy else "standard"

    normalization = False

    # Imbalance handling: only meaningful for classification tasks.
    imbalance_handling = "none"
    if final_task in {"binary_classification", "multiclass_classification"} and target:
        # Data-aware: weight classes only when the target really is imbalanced. profile["class_balance"] (from
        # workflow.profile_dataframe) holds the smallest/largest class-count ratio per low-cardinality column.
        # When it is unavailable, fall back to the old blanket default.
        _ratio = (profile.get("class_balance") or {}).get(target)
        if _ratio is None or float(_ratio) < IMBALANCE_RATIO_THRESHOLD:
            imbalance_handling = "class_weight_balanced"

    # Feature interactions / polynomial features: only for small numeric feature spaces.
    numeric_feature_count = len(profile.get("numeric_columns", []) or [])
    feature_interactions = final_task in {"regression", "binary_classification", "multiclass_classification"} and 1 < numeric_feature_count <= 8
    polynomial_features = {
        "enabled": feature_interactions,
        "degree": 2,
    }

    # Feature selection: kick in once the feature space is large.
    supervised_tasks = {
        "binary_classification", "multiclass_classification",
        "regression", "multioutput_regression",
    }
    feature_selection = {
        "enabled": high_dim > 50,
        "method": "select_k_best" if final_task in supervised_tasks else "variance_threshold",
        "k": min(40, max(10, high_dim // 3)) if high_dim > 50 else 20,
    }

    # Cross-validation strategy.
    if time_column and final_task == "time_series_forecasting":
        cross_validation_strategy = "time_series_split"
    elif final_task in {"binary_classification", "multiclass_classification"} and row_count and row_count < 5000:
        cross_validation_strategy = "stratified_kfold"
    elif final_task in {"regression", "multioutput_regression"} and row_count and row_count < 5000:
        cross_validation_strategy = "kfold"
    else:
        cross_validation_strategy = "train_test_split"
    cv_folds = 5

    default_metrics_plan = metrics_map.get(final_task, [])
    goal_metrics_plan = _reorder_metrics_for_goal(default_metrics_plan, user_goal)
    metric_override_note = None
    if goal_metrics_plan != default_metrics_plan:
        primary_default = PRIMARY_METRIC_BY_TASK.get(final_task, default_metrics_plan[0] if default_metrics_plan else None)
        metric_override_note = {
            "field": "primary_metric",
            "user_chose": None,
            "model_chose": goal_metrics_plan[0],
            "aligned": True,
            "note": (
                f"Ranking metric set to {goal_metrics_plan[0]} (default for "
                f"{final_task} would be {primary_default}) because the stated "
                f"goal emphasized {goal_metrics_plan[0]}."
            ),
        }

    return {
        "suggested_task": suggested_task,
        "task_probabilities": _normalize_probabilities(task_probabilities),
        "final_selected_task": final_task,
        "manual_override_respected": bool(mode == "manual" and manual_task),
        "target_column": target if final_task not in {"clustering", "anomaly_detection", "dimensionality_reduction", "recommendation", "association_analysis"} else None,
        # How `target` above was actually found — see _detect_target_from_schema.
        # None for unsupervised tasks (no target column at all).
        "target_detection_method": (
            target_detection_method
            if final_task not in {"clustering", "anomaly_detection", "dimensionality_reduction", "recommendation", "association_analysis"}
            else None
        ),
        "time_column": time_column,
        "preprocessing": preprocessing,
        "feature_engineering": feature_engineering,
        "dimensionality_reduction": dimensionality_reduction,
        "model_families": TASK_MODEL_FAMILIES.get(final_task, []),
        "metrics": goal_metrics_plan,
        "metric_override_note": metric_override_note,
        "missing_value_strategy": missing_value_strategy,
        "duplicate_handling": duplicate_handling,
        "outlier_strategy": outlier_strategy,
        "encoding_type": encoding_type,
        "scaling_method": scaling_method,
        "normalization": normalization,
        "imbalance_handling": imbalance_handling,
        "feature_interactions": feature_interactions,
        "polynomial_features": polynomial_features,
        "feature_selection": feature_selection,
        "cross_validation_strategy": cross_validation_strategy,
        "cv_folds": cv_folds,
        "next_node": "choose_preprocessing",
        "reasoning_summary": "Deterministic fallback decision was used.",
        # No LLM judgment went into this decision (either the LLM call
        # failed, or decision_mode is "deterministic"/"random" on purpose),
        # so there's no meaningful confidence estimate to give — 0 rather
        # than a fabricated number, with a reason that says why plainly.
        "decision_confidence": 0,
        "decision_confidence_reason": "No LLM call was made for this decision "
            "(deterministic fallback or failed LLM call) — confidence not estimated.",
    }


def normalize_supervisor_decision(
    decision: Dict[str, Any],
    *,
    mode: str,
    manual_task: Optional[str],
    target_column_hint: Optional[str],
    time_column_hint: Optional[str],
    schema: Dict[str, Any],
    user_goal: str = "",
) -> Dict[str, Any]:
    fallback = _deterministic_fallback_decision(
        schema=schema,
        profile={},
        mode=mode,
        manual_task=manual_task,
        target_column_hint=target_column_hint,
        time_column_hint=time_column_hint,
        user_goal=user_goal,
    )

    normalized = dict(fallback)
    normalized.update(decision or {})

    normalized["task_probabilities"] = _normalize_probabilities(normalized.get("task_probabilities", {}))
    normalized["suggested_task"] = normalized.get("suggested_task") or fallback["suggested_task"]
    normalized["final_selected_task"] = manual_task if (mode == "manual" and manual_task) else normalized.get("final_selected_task", normalized["suggested_task"])

    if normalized["final_selected_task"] not in SUPPORTED_TASKS:
        normalized["final_selected_task"] = fallback["final_selected_task"]

    if normalized.get("target_column") not in schema:
        normalized["target_column"] = fallback["target_column"]

    # Track how the final target_column was actually determined. Only derive
    # this fresh when the incoming `decision` didn't already carry it — this
    # function is called a second time (from run_supervisor_decision, after
    # merging in the training-plan LLM's output) with a `decision` that
    # already has a correct value from the first pass, and blindly
    # recomputing here would compare against a plain (profile-less) fallback
    # and could wrongly downgrade an "llm" tag. When it IS missing (the raw,
    # just-parsed LLM JSON never has this key), derive it: if the final
    # target_column matches what the fallback itself would have picked
    # (either the LLM agreed, or its pick was invalid and got replaced by
    # the fallback's above), trust level is the fallback's own method
    # (possibly "last_resort_guess"); otherwise the LLM supplied a genuinely
    # different, schema-valid column, so this counts as "llm". (May be
    # overwritten again below if the goal-text override fires.)
    if "target_detection_method" not in (decision or {}):
        if normalized.get("target_column") == fallback.get("target_column"):
            normalized["target_detection_method"] = fallback.get("target_detection_method")
        else:
            normalized["target_detection_method"] = "llm"

    # The check above only catches a HALLUCINATED column name (not in schema
    # at all). It does nothing when the LLM returns a column that genuinely
    # exists but is the wrong one (e.g. "country" instead of "magnitude") —
    # that case used to sail through untouched and only got caught later by
    # workflow.py's numeric-coercibility hard-correction, which itself has
    # no idea what the *real* target is, just that the LLM's pick can't
    # support the task. If the user didn't give an explicit target_column_hint
    # (that always wins outright) but their goal text names a different,
    # real column than what the LLM picked, prefer the goal-named column —
    # what the user actually typed is stronger evidence than the model's
    # guess.
    if not (target_column_hint and target_column_hint in schema) and user_goal:
        goal_target, _goal_target_method = _detect_target_from_schema(schema, None, user_goal=user_goal)
        if goal_target and goal_target != normalized.get("target_column"):
            # _detect_target_from_schema only returns a non-hint match when it
            # actually found the column name as a whole word in the goal text
            # (or a TARGET_NAME_HINTS match) — re-derive that specifically so
            # a generic hint-list match doesn't override a specific LLM pick.
            goal_lower = str(user_goal).lower()
            col_lower = str(goal_target).lower()
            if col_lower and re.search(rf"\b{re.escape(col_lower)}\b", goal_lower):
                normalized["target_column"] = goal_target
                normalized["target_detection_method"] = "goal_text"

    if normalized.get("time_column") not in schema:
        normalized["time_column"] = fallback["time_column"]

    for key in ("preprocessing", "feature_engineering", "dimensionality_reduction", "model_families", "metrics"):
        value = normalized.get(key, [])
        if isinstance(value, str):
            value = [value]
        elif not isinstance(value, list):
            # The LLM occasionally returns a bare scalar (float/int/bool) or a
            # dict for one of these keys instead of a list — iterating a float
            # raises TypeError: 'float' object is not iterable (crashed
            # control-experiment runs). Treat any non-list, non-str value as
            # "nothing usable here" instead of crashing the whole decision.
            value = []
        normalized[key] = [str(item).strip() for item in value if str(item).strip()]

    # In Auto mode, always train the full task-appropriate candidate pool —
    # never let goal wording ("prioritize simplicity", "prioritize recall",
    # etc.) narrow which model families get *trained*. The supervisor LLM
    # is free to interpret the goal for the fine-grained preprocessing
    # decisions and for the post-hoc explanation, but restricting the
    # candidate pool itself would mean a stated preference for simplicity
    # could silently mean "never even try Gradient Boosting" — capping
    # accuracy without the user ever seeing what they gave up. Manual mode
    # is left alone here since selected_models there is a deliberate,
    # explicit user choice, not an LLM inference from goal phrasing.
    if mode != "manual":
        normalized["model_families"] = list(TASK_MODEL_FAMILIES.get(normalized["final_selected_task"], normalized["model_families"]))

    # ── Validate the new granular decision fields, falling back to safe defaults ──
    mvs = normalized.get("missing_value_strategy")
    if not isinstance(mvs, dict):
        mvs = {}
    numeric_mvs = str(mvs.get("numeric", "")).strip().lower()
    categorical_mvs = str(mvs.get("categorical", "")).strip().lower()
    normalized["missing_value_strategy"] = {
        "numeric": numeric_mvs if numeric_mvs in NUMERIC_IMPUTATION_STRATEGIES else fallback["missing_value_strategy"]["numeric"],
        "categorical": categorical_mvs if categorical_mvs in CATEGORICAL_IMPUTATION_STRATEGIES else fallback["missing_value_strategy"]["categorical"],
    }

    duplicate_handling = str(normalized.get("duplicate_handling", "")).strip().lower()
    normalized["duplicate_handling"] = duplicate_handling if duplicate_handling in DUPLICATE_STRATEGIES else fallback["duplicate_handling"]

    outlier_strategy = str(normalized.get("outlier_strategy", "")).strip().lower()
    normalized["outlier_strategy"] = outlier_strategy if outlier_strategy in OUTLIER_STRATEGIES else fallback["outlier_strategy"]

    encoding_type = str(normalized.get("encoding_type", "")).strip().lower()
    normalized["encoding_type"] = encoding_type if encoding_type in ENCODING_TYPES else fallback["encoding_type"]

    scaling_method = str(normalized.get("scaling_method", "")).strip().lower()
    normalized["scaling_method"] = scaling_method if scaling_method in SCALING_METHODS else fallback["scaling_method"]

    normalized["normalization"] = _bool_or(normalized.get("normalization"), fallback["normalization"])

    imbalance_handling = str(normalized.get("imbalance_handling", "")).strip().lower()
    normalized["imbalance_handling"] = imbalance_handling if imbalance_handling in IMBALANCE_STRATEGIES else fallback["imbalance_handling"]

    normalized["feature_interactions"] = _bool_or(normalized.get("feature_interactions"), fallback["feature_interactions"])

    poly = normalized.get("polynomial_features")
    if not isinstance(poly, dict):
        poly = {}
    try:
        poly_degree = int(poly.get("degree", fallback["polynomial_features"]["degree"]))
    except Exception:
        poly_degree = fallback["polynomial_features"]["degree"]
    normalized["polynomial_features"] = {
        "enabled": _bool_or(poly.get("enabled"), fallback["polynomial_features"]["enabled"]),
        "degree": max(2, min(poly_degree, 3)),
    }

    fsel = normalized.get("feature_selection")
    if not isinstance(fsel, dict):
        fsel = {}
    fsel_method = str(fsel.get("method", "")).strip().lower()
    try:
        fsel_k = int(fsel.get("k", fallback["feature_selection"]["k"]))
    except Exception:
        fsel_k = fallback["feature_selection"]["k"]
    normalized["feature_selection"] = {
        "enabled": _bool_or(fsel.get("enabled"), fallback["feature_selection"]["enabled"]),
        "method": fsel_method if fsel_method in FEATURE_SELECTION_METHODS else fallback["feature_selection"]["method"],
        "k": max(1, fsel_k),
    }

    cv_strategy = str(normalized.get("cross_validation_strategy", "")).strip().lower()
    normalized["cross_validation_strategy"] = cv_strategy if cv_strategy in CV_STRATEGIES else fallback["cross_validation_strategy"]
    try:
        cv_folds = int(normalized.get("cv_folds", fallback["cv_folds"]))
    except Exception:
        cv_folds = fallback["cv_folds"]
    normalized["cv_folds"] = max(2, min(cv_folds, 10))

    normalized["manual_override_respected"] = bool(mode == "manual" and manual_task)
    normalized["next_node"] = normalized.get("next_node") or "choose_preprocessing"
    normalized["reasoning_summary"] = str(normalized.get("reasoning_summary", "")).strip()

    # decision_confidence is the LLM's own self-reported confidence — clamp
    # and type-check it the same defensive way as the rest of this function,
    # since a malformed LLM response (wrong type, out-of-range, missing key)
    # should degrade to "unknown" rather than crash or silently pass through
    # something misleading like a negative or triple-digit percentage.
    try:
        raw_confidence = normalized.get("decision_confidence", fallback["decision_confidence"])
        confidence = int(round(float(raw_confidence)))
        normalized["decision_confidence"] = max(0, min(confidence, 100))
    except (TypeError, ValueError):
        normalized["decision_confidence"] = fallback["decision_confidence"]
    normalized["decision_confidence_reason"] = str(
        normalized.get("decision_confidence_reason") or fallback["decision_confidence_reason"]
    ).strip()

    return normalized


def _training_plan_cache_key(
    *,
    final_selected_task: str,
    target_column: Optional[str],
    time_column: Optional[str],
    user_goal: str,
    profile: Dict[str, Any],
    model: Optional[str] = None,
) -> str:
    """Deterministic hash of every input that actually affects the
    training-plan LLM's answer, plus the model id (a cached answer from one
    model shouldn't be served for a different one). Uses the same
    json.dumps(..., default=str) as the real prompt payload so two calls
    with equivalent-but-differently-ordered dicts still hash the same via
    sort_keys."""
    payload = json.dumps(
        {
            "task": final_selected_task,
            "target_column": target_column,
            "time_column": time_column,
            "user_goal": user_goal,
            "profile": profile,
            "model": model or AUTOML_TRAINING_MODEL,
            "temperature": AUTOML_TRAINING_TEMPERATURE,
            "prompt_variant": SUPERVISOR_PROMPT_VARIANT,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _read_training_plan_cache(cache_key: str) -> Optional[Dict[str, Any]]:
    """Returns {"plan": ..., "tokens": ...} on a fresh cache hit, else None.
    Any problem reading the cache (corrupt file, permissions, missing dir)
    is treated as a miss — caching is a pure optimization and must never be
    able to break a run."""
    path = TRAINING_PLAN_CACHE_DIR / f"{cache_key}.json"
    try:
        if not path.exists():
            return None
        if time.time() - path.stat().st_mtime > TRAINING_PLAN_CACHE_TTL_SECONDS:
            return None
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _write_training_plan_cache(cache_key: str, plan: Dict[str, Any], tokens: Dict[str, Optional[int]]) -> None:
    """Best-effort write; failures are swallowed for the same reason as
    above — a cache-write failure should never surface as a training-plan
    failure."""
    try:
        TRAINING_PLAN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = TRAINING_PLAN_CACHE_DIR / f"{cache_key}.json"
        with path.open("w", encoding="utf-8") as f:
            json.dump({"plan": plan, "tokens": tokens}, f)
    except Exception:
        pass


def _run_training_plan_llm(
    *,
    final_selected_task: str,
    target_column: Optional[str],
    time_column: Optional[str],
    user_goal: str,
    profile: Dict[str, Any],
    model: Optional[str] = None,
) -> tuple[Optional[Dict[str, Any]], Optional[float], Dict[str, Optional[int]], Optional[str]]:
    """
    Calls the second, dedicated training-plan LLM (Groq/Llama in the flowchart).
    Returns (parsed_plan_or_None, latency_seconds_or_None, token_usage_dict, error_or_None).
    Returns None for the plan on any failure so the caller can keep the
    supervisor's own (or the deterministic fallback's) training-related fields.

    error is None on success. On failure it's the exception type + message —
    previously this was a bare `except Exception: return None, ...` with no
    record of WHY the call failed (timeout vs malformed JSON vs bad API key
    vs rate limit all looked identical: just "training_plan_source=fallback"),
    which made it impossible to tell "the LLM agreed with the fallback" apart
    from "the LLM call never actually happened" for this branch — the same
    gap the supervisor LLM had before its own error tracking was added.

    Caching: identical (task, target_column, time_column, user_goal, profile,
    model, temperature) inputs are cached to disk under
    TRAINING_PLAN_CACHE_DIR for TRAINING_PLAN_CACHE_TTL_SECONDS (default
    24h). This specifically targets control_experiment.py's ablation
    matrix: every repeat_idx of the same (dataset, condition) cell calls
    this function with IDENTICAL inputs, but each repeat runs in its own
    subprocess (see control_experiment.py's _run_worker_cell), so an
    in-memory cache wouldn't survive across repeats — a disk cache does.
    In practice, hitting Groq's free-tier 100k-tokens/day cap partway
    through a 10-repeat cell used to make every remaining repeat fall back
    silently (see training_llm_error in past results) even though those
    repeats were asking the LLM the exact same question. A cache hit skips
    the network call (and the token spend) entirely.

    Retries: on failure, retries once after a short delay — but ONLY for
    errors a quick retry could plausibly help with (timeouts, connection
    errors, malformed JSON). Rate-limit errors are deliberately NOT
    retried here: Groq's own error message reports waits of 10-20+ minutes
    for the free tier's daily cap, and blocking a training run that long is
    worse than just falling back — the cache above, not a retry loop, is
    what actually keeps most runs from hitting the rate limit in the first
    place.
    """
    cache_key = _training_plan_cache_key(
        final_selected_task=final_selected_task,
        target_column=target_column,
        time_column=time_column,
        user_goal=user_goal,
        profile=profile,
        model=model,
    )
    # FIX (small item): AUTOML_TRAINING_PLAN_CACHE=0 disables the disk cache so
    # repeats get independent training-plan samples. Leave it on for the app.
    cached = _read_training_plan_cache(cache_key) if os.environ.get("AUTOML_TRAINING_PLAN_CACHE", "1") != "0" else None
    if cached is not None:
        logger.info("Training-plan LLM cache hit (key=%s…) — skipping network call.", cache_key[:12])
        return cached.get("plan"), 0.0, (cached.get("tokens") or {}), None

    # PATCH: was 2 attempts / 2s flat. A 503 "Service temporarily overloaded"
    # burst outlasts a 2s retry and silently downgrades that run to the fallback
    # training plan. 4 attempts with exponential backoff (2s, 4s, 8s); 429s are
    # still NOT retried, see docstring.
    max_attempts = 4
    retry_delay_seconds = 2.0
    # Total wall-clock cap across ALL attempts. 4 attempts x AUTOML_TRAINING_TIMEOUT (90s) + backoff was ~374s on its own,
    # which together with the supervisor/tuning/report budgets could exceed the cell's hard timeout.
    _TRAINING_TOTAL_BUDGET_SECONDS = float(os.environ.get("AUTOML_TRAINING_TOTAL_BUDGET", "240"))
    _loop_start = time.time()
    last_error: Optional[str] = None
    last_latency = 0.0
    for attempt in range(1, max_attempts + 1):
        t0 = time.time()
        try:
            llm = build_training_llm(model=model)
            chain = TRAINING_PROMPT | llm
            response = chain.invoke(
                {
                    "final_selected_task": final_selected_task,
                    "target_column": target_column or "",
                    "time_column": time_column or "",
                    "user_goal": user_goal or "",
                    "profile": json.dumps(profile, indent=2, default=str),
                }
            )
            latency = time.time() - t0
            tokens = _extract_token_usage(response)
            content = _extract_text_content(response)
            parsed = json.loads(_json_only(content))
            plan = parsed if isinstance(parsed, dict) else None
            if plan is not None and os.environ.get("AUTOML_TRAINING_PLAN_CACHE", "1") != "0":
                _write_training_plan_cache(cache_key, plan, tokens)
            return plan, latency, tokens, None
        except Exception as exc:  # noqa: BLE001 — one failed call must not break the run
            error = f"{type(exc).__name__}: {exc}"
            last_error = error
            last_latency = time.time() - t0
            is_rate_limit = "rate_limit" in error.lower() or "429" in error
            # PATCH: errors that will not fix themselves (bad key, retired model id) fail fast.
            _low = error.lower()
            is_permanent = any(t in _low for t in (" 400", " 401", " 403", " 404", "authentication", "not found"))
            _next_delay = retry_delay_seconds * (2 ** (attempt - 1))
            _over_budget = (time.time() - _loop_start) + _next_delay + AUTOML_TRAINING_TIMEOUT > _TRAINING_TOTAL_BUDGET_SECONDS
            if is_rate_limit or is_permanent or attempt == max_attempts or _over_budget:
                logger.warning("Training-plan LLM call failed, keeping fallback training fields: %s", error)
                return None, last_latency, {}, error
            logger.warning(
                "Training-plan LLM call failed (attempt %d/%d), retrying: %s",
                attempt, max_attempts, error,
            )
            time.sleep(retry_delay_seconds * (2 ** (attempt - 1)))

    return None, last_latency, {}, last_error


def _extract_token_usage(response: Any) -> Dict[str, Optional[int]]:
    """
    Best-effort token-usage extraction that works across LangChain chat-model
    backends (HuggingFace, Groq, etc). Prefers the standardized
    `usage_metadata` attribute on AIMessage; falls back to provider-specific
    `response_metadata['token_usage']` shapes. Returns a dict with
    input/output/total tokens, any of which may be None if unavailable.
    """
    usage = getattr(response, "usage_metadata", None) or {}
    input_tokens = usage.get("input_tokens") if isinstance(usage, dict) else None
    output_tokens = usage.get("output_tokens") if isinstance(usage, dict) else None
    total_tokens = usage.get("total_tokens") if isinstance(usage, dict) else None

    if total_tokens is None:
        meta = getattr(response, "response_metadata", None) or {}
        token_usage = meta.get("token_usage") if isinstance(meta, dict) else None
        if isinstance(token_usage, dict):
            input_tokens = input_tokens if input_tokens is not None else token_usage.get("prompt_tokens")
            output_tokens = output_tokens if output_tokens is not None else token_usage.get("completion_tokens")
            total_tokens = token_usage.get("total_tokens") or (
                (input_tokens or 0) + (output_tokens or 0) if (input_tokens or output_tokens) else None
            )

    return {"input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": total_tokens}


def _random_decision(
    *,
    fallback: Dict[str, Any],
    schema: Dict[str, Any],
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Ablation baseline: produces a structurally-valid decision by randomly
    sampling among the *allowed* values for each fine-grained field, instead
    of using the LLM or the heuristic fallback's reasoning.

    Task/target/time-column detection is intentionally kept identical to the
    deterministic fallback (randomizing those would just break the pipeline
    rather than test whether "steering" is happening) — everything the
    supervisor actually *decides* about preprocessing/modeling is randomized.
    This isolates what the LLM contributes over pure chance, complementing
    the "LLM vs deterministic-fallback" comparison.
    """
    rng = random.Random(seed)   # seed comes from run_supervisor_decision(random_seed=...) so repeats are reproducible
    decision = dict(fallback)

    final_task = decision["final_selected_task"]
    is_classification = final_task in {"binary_classification", "multiclass_classification"}
    is_time_series = final_task == "time_series_forecasting"

    numeric_strategy = rng.choice(sorted(NUMERIC_IMPUTATION_STRATEGIES))
    categorical_strategy = rng.choice(sorted(CATEGORICAL_IMPUTATION_STRATEGIES))
    decision["missing_value_strategy"] = {"numeric": numeric_strategy, "categorical": categorical_strategy}
    decision["duplicate_handling"] = rng.choice(sorted(DUPLICATE_STRATEGIES))
    decision["outlier_strategy"] = rng.choice(sorted(OUTLIER_STRATEGIES))
    decision["encoding_type"] = rng.choice(sorted(ENCODING_TYPES))
    decision["scaling_method"] = rng.choice(sorted(SCALING_METHODS))
    decision["normalization"] = rng.choice([True, False])
    decision["imbalance_handling"] = rng.choice(sorted(IMBALANCE_STRATEGIES)) if is_classification else "none"
    # Feasibility constraint, same rationale as the task/target/model-family
    # constraints above: polynomial expansion / interactions are only sampled
    # when the numeric feature space is small enough (<= 8, the same rule the
    # deterministic fallback uses). Otherwise degree-3 expansion of ~18 numeric
    # columns creates thousands of features and a single CV trial can stall the
    # whole process (seen: earthquake_data.csv random cell hit the 900s kill).
    # The fallback already applied that rule (1 < numeric cols <= 8), so reuse its verdict.
    _poly_feasible = bool(
        fallback.get("feature_interactions")
        or (fallback.get("polynomial_features") or {}).get("enabled")
    )
    decision["feature_interactions"] = rng.choice([True, False]) if _poly_feasible else False
    decision["polynomial_features"] = {
        "enabled": rng.choice([True, False]) if _poly_feasible else False,
        "degree": rng.choice([2, 3]) if _poly_feasible else 2,
    }
    fs_enabled = rng.choice([True, False])
    decision["feature_selection"] = {
        "enabled": fs_enabled,
        "method": rng.choice(sorted(FEATURE_SELECTION_METHODS - {"none"})) if fs_enabled else "none",
        "k": rng.choice([10, 20, 30, 40]),
    }

    allowed_cv = {"time_series_split"} if is_time_series else (CV_STRATEGIES - {"time_series_split"})
    decision["cross_validation_strategy"] = rng.choice(sorted(allowed_cv))
    decision["cv_folds"] = rng.randint(3, 10)

    # Random non-empty subset of the task-appropriate model families / feature
    # engineering / dimensionality-reduction steps (kept task-appropriate so
    # the run can still actually train, same rationale as task detection above).
    def _random_nonempty_subset(items: List[str]) -> List[str]:
        items = list(items)
        if not items:
            return []
        k = rng.randint(1, len(items))
        return rng.sample(items, k)

    if fallback.get("model_families"):
        decision["model_families"] = _random_nonempty_subset(fallback["model_families"])
    if fallback.get("feature_engineering"):
        decision["feature_engineering"] = rng.sample(
            fallback["feature_engineering"], rng.randint(0, len(fallback["feature_engineering"]))
        )
    if fallback.get("dimensionality_reduction"):
        decision["dimensionality_reduction"] = rng.sample(
            fallback["dimensionality_reduction"], rng.randint(0, len(fallback["dimensionality_reduction"]))
        )

    # The ranking metric is metrics[0]. `decision = dict(fallback)` copied the fallback's metrics list, which
    # _reorder_metrics_for_goal() had already reordered by goal KEYWORD ("accuracy" -> accuracy first). So the random
    # baseline silently reached the accuracy/recall ranking metric by keyword match in 10/10 runs (same as the
    # deterministic rule), i.e. it was NOT goal-blind and not a chance baseline for that field. Shuffle it. This draw is
    # placed LAST so every other random field keeps the value it had under the same seed.
    if decision.get("metrics"):
        _metrics = list(decision["metrics"])
        rng.shuffle(_metrics)
        decision["metrics"] = _metrics

    decision["reasoning_summary"] = "Random ablation baseline: fine-grained fields sampled uniformly at random."
    decision["decision_confidence"] = 0
    decision["decision_confidence_reason"] = (
        "No LLM call was made — fields were sampled uniformly at random for the ablation study."
    )
    return decision


def run_supervisor_decision(
    *,
    profile: Dict[str, Any],
    schema: Dict[str, Any],
    sample_rows: List[Dict[str, Any]],
    mode: str = "auto",
    manual_task: Optional[str] = None,
    target_column_hint: Optional[str] = None,
    time_column_hint: Optional[str] = None,
    user_goal: str = "",
    decision_mode: str = "llm",
    supervisor_model: Optional[str] = None,
    random_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    random_seed: seeds decision_mode="random" so an ablation repeat can be
    reproduced exactly (None = unseeded, the old behaviour). Ignored otherwise.

    decision_mode:
        "llm"           -> default: supervisor LLM + training-plan LLM (as before)
        "deterministic" -> skip both LLM calls; use _deterministic_fallback_decision only
        "random"        -> skip both LLM calls; use a randomized-but-valid config
    The latter two exist purely for the ablation study in control_experiment.py,
    isolating what the LLM contributes over a heuristic or over chance.

    supervisor_model: optional NVIDIA NIM model id override, forwarded to
    build_supervisor_llm(). None (default) preserves existing behaviour
    (AUTOML_SUPERVISOR_MODEL from config.py). Only meaningful when
    decision_mode == "llm" — ignored for "deterministic"/"random" since
    those never call an LLM. Used by the cross-model generalization ablation
    (control_experiment.py --supervisor-models) to run the identical
    decision pipeline through more than one model and compare.
    """
    fallback = _deterministic_fallback_decision(
        schema=schema,
        profile=profile,
        mode=mode,
        manual_task=manual_task,
        target_column_hint=target_column_hint,
        time_column_hint=time_column_hint,
        user_goal=user_goal,
    )

    decision_mode = (decision_mode or "llm").strip().lower()
    if decision_mode not in {"llm", "deterministic", "random"}:
        decision_mode = "llm"

    if decision_mode == "deterministic":
        decision = dict(fallback)
        decision["training_plan_source"] = "fallback"
        decision["decision_mode"] = "deterministic"
        decision["supervisor_llm_latency_seconds"] = None
        decision["supervisor_llm_tokens"] = {}
        decision["supervisor_llm_error"] = None
        decision["training_llm_latency_seconds"] = None
        decision["training_llm_tokens"] = {}
        decision["training_llm_error"] = None
        decision["supervisor_model"] = None  # no model call made
        return decision

    if decision_mode == "random":
        decision = _random_decision(fallback=fallback, schema=schema, seed=random_seed)
        decision["random_seed"] = random_seed
        decision["training_plan_source"] = "fallback"
        decision["decision_mode"] = "random"
        decision["supervisor_llm_latency_seconds"] = None
        decision["supervisor_llm_tokens"] = {}
        decision["supervisor_llm_error"] = None
        decision["training_llm_latency_seconds"] = None
        decision["training_llm_tokens"] = {}
        decision["training_llm_error"] = None
        decision["supervisor_model"] = None  # no model call made
        return decision

    # ── decision_mode == "llm" (default, unchanged behaviour) ────────────────
    supervisor_latency: Optional[float] = None
    supervisor_tokens: Dict[str, Optional[int]] = {}

    # ── Stage 1: supervisor LLM decides task + preprocessing plan ────────────
    # Hard wall-clock ceiling on the network call itself. HuggingFaceEndpoint
    # (free serverless HF Inference API) has no built-in request timeout, and
    # a cold/queued model on that tier can otherwise block chain.invoke() for
    # tens of minutes with no exception raised — the `except Exception` below
    # only helps once the call actually errors, not while it's just pending.
    # Wrapping the call in a thread with .result(timeout=...) turns "hangs
    # indefinitely" into "falls back after N seconds", same fallback path as
    # any other failure.
    SUPERVISOR_LLM_TIMEOUT_SECONDS = AUTOML_SUPERVISOR_TIMEOUT

    # Computed once per call (schema/profile don't change across candidate
    # models within this invocation) — same structural evidence
    # _detect_target_from_schema's last-resort path uses, now surfaced to
    # the LLM itself instead of only being available after the fact.
    target_candidate_ranking = _rank_target_candidates(schema, profile)

    def _call_supervisor_llm(model_id: str):
        # nemotron-3-super spends part of its budget on chain-of-thought
        # before emitting the actual JSON decision object. The prompt here
        # (full profile/schema/sample_rows) is large, so the reasoning alone
        # was exhausting the old 900-token default before any "{...}" ever
        # appeared — _json_only() then fell back to the raw reasoning text,
        # json.loads() failed with "Expecting value: line 1 column 1", and
        # every run silently landed on the deterministic fallback instead of
        # the LLM's actual decision. Bumped to 2000; the 25s wall-clock
        # timeout below is still what keeps this call fast-failing, this
        # only affects how much the model is *allowed* to say once it
        # responds within that window.
        llm = build_supervisor_llm(
            timeout=SUPERVISOR_LLM_TIMEOUT_SECONDS, model=model_id, max_tokens=2000
        )
        chain = SUPERVISOR_PROMPT | llm
        return chain.invoke(
            {
                "mode": mode,
                "manual_task": manual_task or "",
                "target_column_hint": target_column_hint or "",
                "time_column_hint": time_column_hint or "",
                "user_goal": user_goal or "",
                "profile": json.dumps(profile, indent=2, default=str),
                "target_candidate_ranking": json.dumps(target_candidate_ranking, indent=2, default=str),
                "schema": json.dumps(schema, indent=2, default=str),
                "sample_rows": json.dumps(sample_rows, indent=2, default=str),
            }
        )

    # ── Which model(s) to try, in order ──────────────────────────────────────
    # If the caller pinned a specific model (supervisor_model is not None —
    # this is how control_experiment.py's --supervisor-models cross-model
    # ablation isolates "what does model X decide"), respect that exactly and
    # do NOT fall back to a second model: falling back there would silently
    # contaminate the ablation's "which model produced this decision" signal.
    # In normal ("just run the app") use, supervisor_model is None, and we
    # get to choose — so try AUTOML_SUPERVISOR_MODEL first, and if that call
    # errors for ANY reason (timeout, rate limit, model temporarily
    # unavailable, malformed response), try AUTOML_SUPERVISOR_MODEL_ALT once
    # before giving up on the LLM entirely and dropping to the deterministic
    # fallback. This trades a bit of extra worst-case latency (at most one
    # more SUPERVISOR_LLM_TIMEOUT_SECONDS) for a real LLM decision surviving
    # a single provider/model hiccup instead of silently downgrading every
    # such run to decision_mode "llm" in name only.
    if supervisor_model is not None:
        candidate_models = [supervisor_model]
    else:
        candidate_models = [AUTOML_SUPERVISOR_MODEL]
        # AUTOML_SUPERVISOR_FALLBACK=0 (set by control_experiment.py) disables the silent ALT-model
        # retry so an experiment cell never mixes two supervisor models under one label.
        if (
            AUTOML_SUPERVISOR_MODEL_ALT
            and AUTOML_SUPERVISOR_MODEL_ALT != AUTOML_SUPERVISOR_MODEL
            and os.environ.get("AUTOML_SUPERVISOR_FALLBACK", "1") != "0"
        ):
            candidate_models.append(AUTOML_SUPERVISOR_MODEL_ALT)

    supervisor_llm_error: Optional[str] = None
    model_errors: List[str] = []
    # Audit trail: the raw text each supervisor call returned (one entry per candidate model tried), kept so a
    # reviewer can see exactly what the LLM said before normalisation / hard corrections. Stored on the decision
    # as "supervisor_raw_response"; control_experiment.py writes it to the results CSV.
    raw_supervisor_responses: List[str] = []
    successful_model: Optional[str] = None
    decision: Optional[Dict[str, Any]] = None

    for attempt_index, candidate_model in enumerate(candidate_models):
        is_last_candidate = attempt_index == len(candidate_models) - 1

        # Not using `with ThreadPoolExecutor(...) as _pool:` on purpose: that
        # context manager's __exit__ calls shutdown(wait=True), which blocks
        # until the submitted thread finishes on its own — even after
        # future.result(timeout=...) has already raised TimeoutError. Since
        # Python threads can't be killed, a hung/slow HTTP call previously
        # turned a "25 second timeout" into however long the real request took
        # (observed: multiple runs blocked for 100s-plus seconds, one for
        # ~8 hours). shutdown(wait=False) below lets this function return in
        # ~25s regardless of what the abandoned thread is still doing.
        _pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        content: Optional[str] = None
        try:
            t0 = time.time()
            future = _pool.submit(_call_supervisor_llm, candidate_model)
            response = future.result(timeout=SUPERVISOR_LLM_TIMEOUT_SECONDS)
            supervisor_latency = time.time() - t0
            supervisor_tokens = _extract_token_usage(response)
            content = _extract_text_content(response)
            _raw_idx = len(raw_supervisor_responses)
            raw_supervisor_responses.append(
                f"[{candidate_model}|prompt={SUPERVISOR_PROMPT_VARIANT}"
                f"{'+imbnote' if (_IMBALANCE_NOTE_ON and SUPERVISOR_PROMPT_VARIANT == 'neutral') else ''}] {content}")
            parsed = json.loads(_json_only(content))
            _undecided = _undecided_fields(parsed)
            if _undecided:
                raw_supervisor_responses[_raw_idx] = raw_supervisor_responses[_raw_idx].replace(
                    "] ", f"|silently_defaulted={','.join(_undecided)}] ", 1)
            decision = normalize_supervisor_decision(
                parsed,
                mode=mode,
                manual_task=manual_task,
                target_column_hint=target_column_hint,
                time_column_hint=time_column_hint,
                schema=schema,
                user_goal=user_goal,
            )
            successful_model = candidate_model
        except concurrent.futures.TimeoutError:
            supervisor_latency = SUPERVISOR_LLM_TIMEOUT_SECONDS
            attempt_error = (
                f"TimeoutError: supervisor LLM call to {candidate_model!r} did not return "
                f"within {SUPERVISOR_LLM_TIMEOUT_SECONDS}s"
            )
            model_errors.append(attempt_error)
            logger.warning(
                "Supervisor LLM call to %r timed out after %ss%s.",
                candidate_model,
                SUPERVISOR_LLM_TIMEOUT_SECONDS,
                "; using deterministic fallback" if is_last_candidate else f"; trying {candidate_models[attempt_index + 1]!r} next",
            )
        except Exception as exc:
            # Previously: `except Exception: decision = dict(fallback)` with no
            # logging at all, so every failure mode (bad/missing API key, wrong
            # model id, malformed JSON response, rate limit, network error) was
            # indistinguishable from a deliberate deterministic run. Record the
            # exception type/message so it's visible in state/results instead.
            attempt_error = f"{type(exc).__name__} ({candidate_model}): {exc}"
            model_errors.append(attempt_error)
            # `content` is only set once the LLM call itself returned — if the
            # failure was a JSON parse/normalize error, this logs the exact
            # raw text that failed so you can see WHY (truncated mid-object,
            # wrapped in markdown fences, trailing commentary after the JSON,
            # etc.) instead of just the parser's line/column complaint. None
            # if the call itself never returned (e.g. request-level error).
            logger.warning(
                "Supervisor LLM call to %r failed%s: %s\nRaw content (%s): %r\n%s",
                candidate_model,
                "; using deterministic fallback" if is_last_candidate else f"; trying {candidate_models[attempt_index + 1]!r} next",
                attempt_error,
                "not received" if content is None else f"{len(content)} chars",
                None if content is None else content[:2000],
                traceback.format_exc(),
            )
        finally:
            _pool.shutdown(wait=False)

        if decision is not None:
            break

    if decision is None:
        # Every candidate model failed — fall back to the deterministic
        # decision, same as before. Join all attempts' errors so it's visible
        # that a fallback model was even tried, not just that "the LLM" failed.
        supervisor_llm_error = " | ".join(model_errors) if model_errors else None
        decision = dict(fallback)
    else:
        supervisor_llm_error = None
        # A later attempt succeeding after an earlier one failed is still
        # worth recording, even though the run's decision_mode stays "llm" —
        # otherwise a transient primary-model outage silently looks
        # identical to "the primary model always answers this fast."
        if model_errors:
            decision["supervisor_fallback_note"] = (
                f"{candidate_models[0]!r} failed ({model_errors[0]}); "
                f"succeeded on fallback model {successful_model!r}."
            )

    decision["supervisor_llm_latency_seconds"] = supervisor_latency
    decision["supervisor_llm_tokens"] = supervisor_tokens
    decision["supervisor_llm_error"] = supervisor_llm_error

    # ── Stage 2: dedicated training-plan LLM refines model_families / metrics /
    # imbalance handling / CV strategy, independently of the supervisor LLM.
    # This mirrors the flowchart's separate "Training plan" branch and lets you
    # use a different model (e.g. Groq Llama 3.1 70B) purely for training decisions.
    training_plan, training_latency, training_tokens, training_llm_error = _run_training_plan_llm(
        final_selected_task=decision["final_selected_task"],
        target_column=decision.get("target_column"),
        time_column=decision.get("time_column"),
        user_goal=user_goal,
        profile=profile,
        model=supervisor_model,  # FIX 7: None -> AUTOML_TRAINING_MODEL (app default)
    )
    decision["training_llm_latency_seconds"] = training_latency
    decision["training_llm_tokens"] = training_tokens
    decision["training_llm_error"] = training_llm_error

    if training_plan:
        merged = dict(decision)
        merged.update({k: v for k, v in training_plan.items() if k != "reasoning_summary"})
        training_reasoning = str(training_plan.get("reasoning_summary", "")).strip()
        if training_reasoning:
            merged["reasoning_summary"] = (
                f"{decision.get('reasoning_summary', '')} | Training plan: {training_reasoning}".strip(" |")
            )
        decision = normalize_supervisor_decision(
            merged,
            mode=mode,
            manual_task=manual_task,
            target_column_hint=target_column_hint,
            time_column_hint=time_column_hint,
            schema=schema,
            user_goal=user_goal,
        )
        decision["training_plan_source"] = "llm"
    else:
        decision["training_plan_source"] = "fallback"

    # normalize_supervisor_decision rebuilds the dict from a fresh fallback +
    # overrides, so re-attach the cost/latency instrumentation which isn't a
    # normal decision field.
    decision["supervisor_llm_latency_seconds"] = supervisor_latency
    decision["supervisor_llm_tokens"] = supervisor_tokens
    decision["supervisor_llm_error"] = supervisor_llm_error
    decision["training_llm_latency_seconds"] = training_latency
    decision["training_llm_tokens"] = training_tokens
    decision["training_llm_error"] = training_llm_error
    decision["supervisor_raw_response"] = ("\n---\n".join(raw_supervisor_responses)[:20000]) or None
    decision["decision_mode"] = "llm"
    # Which model id actually PRODUCED this decision — successful_model if
    # any candidate call succeeded (may be the fallback model, not the
    # primary one — see supervisor_fallback_note above when that happened),
    # otherwise the primary model that was requested/attempted first, so a
    # fully-failed row still shows what was tried. Distinct from before: this
    # used to always show the originally-requested model even when a
    # fallback model was the one that actually answered, which would have
    # made the cross-model ablation misattribute fallback-model decisions to
    # the primary model.
    decision["supervisor_model"] = successful_model or candidate_models[0]

    # Covers the LLM path (supervisor LLM and/or training-plan LLM succeeded):
    # _deterministic_fallback_decision already sets this for decision_mode
    # "deterministic"/"random", which return early above and never reach here.
    # This just records whether whatever produced the final "metrics" list
    # (LLM or fallback-inside-this-function) put a non-default metric first —
    # same shape as the fallback's note, so report code doesn't need to care
    # which path produced it.
    if decision.get("metric_override_note") is None:
        llm_metrics_plan = decision.get("metrics") or []
        final_task_for_note = decision.get("final_selected_task", "")
        primary_default = PRIMARY_METRIC_BY_TASK.get(final_task_for_note)
        if llm_metrics_plan and primary_default and llm_metrics_plan[0] != primary_default:
            decision["metric_override_note"] = {
                "field": "primary_metric",
                "user_chose": None,
                "model_chose": llm_metrics_plan[0],
                "aligned": True,
                "note": (
                    f"Ranking metric set to {llm_metrics_plan[0]} (default for "
                    f"{final_task_for_note} would be {primary_default}) — the "
                    "training plan ordered metrics with this one first."
                ),
            }

    return decision