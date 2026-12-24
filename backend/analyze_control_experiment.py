from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon, friedmanchisquare, mannwhitneyu, shapiro

try:
    import scikit_posthocs as sp
    _HAS_POSTHOCS = True
except ImportError:
    _HAS_POSTHOCS = False

try:
    from statsmodels.stats.anova import AnovaRM
    from statsmodels.stats.multicomp import pairwise_tukeyhsd
    _HAS_STATSMODELS = True
except ImportError:
    _HAS_STATSMODELS = False

TARGET_METRIC = {
    # Simplicity is measured by the interpretability rank of the model that won (0 = linear ... 6 = MLP; derived
    # in _add_derived_goal_columns). It used to be n_features_used, but the pipeline only prunes features when a
    # dataset has > 50 of them, so on small datasets that column is constant and the goal could never "pass".
    "simplicity": ("best_model_interpretability_rank", "decrease"),
    # Was ("accuracy", "increase"). "accuracy" is a classification-only
    # metric and is null for every regression-task run, so on a
    # regression dataset this condition's goal-adherence test had zero
    # valid rows to test — not a display gap, the row itself had nothing
    # in it. primary_metric_value (written by control_experiment.py) is
    # the task-aware outcome metric — rmse for regression, f1 for
    # classification, etc., picked per config.PRIMARY_METRIC_BY_TASK and
    # sign-normalized via config.METRIC_OPTIMIZATION so higher is always
    # better — so "increase" is correct here regardless of task type.
    # accuracy_goal_metric = the accuracy column where it exists (classification), else primary_metric_value
    # (so regression cells still have a value). primary_metric_value alone is F1 on binary classification.
    "accuracy": ("accuracy_goal_metric", "increase"),
    "recall": ("recall", "increase"),
}

# Mirror of _INTERPRETABILITY_RANK in graph/model_recommender.py (lower = simpler). main() prefers importing the
# real table so the two cannot drift; this copy is only the fallback when graph/ is not importable.
_FALLBACK_INTERPRETABILITY_RANK = {
    "linear_regression": 0, "logistic_regression": 0, "ridge": 0, "lasso": 0, "elasticnet": 0,
    "decision_tree": 1, "decision_tree_regressor": 1, "knn": 2, "knn_regressor": 2,
    "random_forest": 3, "random_forest_regressor": 3, "adaboost": 3, "adaboost_regressor": 3,
    "svc_rbf": 4, "svr": 4, "gradient_boosting": 5, "gradient_boosting_regressor": 5,
    "xgboost": 5, "xgboost_regressor": 5, "lightgbm": 5, "lightgbm_regressor": 5,
    "catboost": 5, "catboost_regressor": 5, "mlp": 6, "mlp_regressor": 6,
}


def _add_derived_goal_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Adds the goal-matched outcome columns TARGET_METRIC refers to, without touching any recorded value."""
    df = df.copy()
    if "accuracy" in df.columns and "primary_metric_value" in df.columns:
        df["accuracy_goal_metric"] = pd.to_numeric(df["accuracy"], errors="coerce").fillna(
            pd.to_numeric(df["primary_metric_value"], errors="coerce"))
    elif "primary_metric_value" in df.columns:
        df["accuracy_goal_metric"] = pd.to_numeric(df["primary_metric_value"], errors="coerce")
    if "best_model" in df.columns or "recommended_model" in df.columns:
        try:
            from graph.model_recommender import _INTERPRETABILITY_RANK as _rank  # noqa: WPS433 - optional
        except Exception:  # noqa: BLE001 - analysis must still run without the app's dependencies
            _rank = _FALLBACK_INTERPRETABILITY_RANK
        if "best_model" in df.columns:
            df["best_model_interpretability_rank"] = df["best_model"].map(_rank)
        # The frozen simplicity criterion uses the GOAL-AWARE pick (recommended_model); best_model is the
        # goal-blind metric winner by design. Old CSVs without the column fall back to best_model (flagged).
        if "recommended_model" in df.columns:
            df["recommended_model_interpretability_rank"] = df["recommended_model"].map(_rank)
        elif "best_model" in df.columns:
            df["recommended_model_interpretability_rank"] = df["best_model_interpretability_rank"]
            print("[warn] no 'recommended_model' column: acceptance criteria use best_model's interpretability "
                  "rank, which cannot respond to the goal. Re-run control_experiment.py for a valid simplicity check.")
    # Degenerate run: constant predictor (balanced accuracy == chance for 2 classes). Its recall/precision is meaningless.
    if "balanced_accuracy" in df.columns and "final_selected_task" in df.columns:
        _bal = pd.to_numeric(df["balanced_accuracy"], errors="coerce")
        df["degenerate_run"] = (df["final_selected_task"] == "binary_classification") & (_bal <= 0.5 + 1e-9)
    else:
        df["degenerate_run"] = False
    return df

# Was ("accuracy", ...) — same reasoning as TARGET_METRIC above:
# primary_metric_value is populated for every task; "accuracy" only for
# classification, which silently zeroed out every regression cell in
# the ablation matrix.
ABLATION_METRICS = ("primary_metric_value", "n_features_used", "best_model_fit_seconds")
DECISION_MODES_ORDER = ("llm", "deterministic", "random")


# ── Fallback-row exclusion + goal applicability (patch) ─────────────────────
# A row labelled decision_mode="llm" whose supervisor/training LLM call errored
# (e.g. a 503) actually ran the deterministic fallback. Scoring it as an LLM
# decision can manufacture a "goal effect" out of an API outage.
# supervisor_fallback_note = the decision was served by a DIFFERENT model than the one the row is labelled with
# (check_run.py already treats it as a fallback; the analyzer previously did not, so the two could disagree).
LLM_ERROR_COLS = ("supervisor_llm_error", "training_llm_error", "supervisor_fallback_note")
MIN_CLEAN_REPEATS = 3
CLASSIFICATION_TASKS = {"binary_classification", "multiclass_classification", "multilabel_classification"}


def _blank(series: pd.Series) -> pd.Series:
    return series.isna() | series.astype(str).str.strip().isin(["", "nan", "None"])


def fallback_row_mask(df: pd.DataFrame) -> pd.Series:
    """True for llm-mode rows where an LLM decision call failed (fallback used)."""
    bad = pd.Series(False, index=df.index)
    is_llm = df.get("decision_mode", pd.Series("llm", index=df.index)) == "llm"
    for col in LLM_ERROR_COLS:
        if col in df.columns:
            bad |= ~_blank(df[col])
    if "llm_fell_back" in df.columns:   # written by control_experiment.py; the columns above cover older CSVs
        bad |= df["llm_fell_back"].astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes"])
    return bad & is_llm


def exclude_fallback_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[~fallback_row_mask(df)].copy()


def data_quality_report(df: pd.DataFrame) -> None:
    """Prints which rows are excluded from decision-level sections and why, and
    warns about cells left with too few clean repeats. 503s are failures to
    report (section 4b) and re-run, not decisions to score."""
    bad = fallback_row_mask(df)
    print("=" * 78)
    print("0. DATA QUALITY - rows excluded from decision-level sections (2, 2b, 3, 5, 6, 7, 8)")
    print("=" * 78)
    if not bad.any():
        print("No llm-mode rows had supervisor/training LLM errors. All rows are used.")
    else:
        print(f"{int(bad.sum())}/{len(df)} rows ran the deterministic fallback after an LLM call failed. "
              f"They are EXCLUDED from every section below except 4, 4b and 4c (cost and failure analysis):\n")
        for _, r in df[bad].sort_values(["dataset", "condition", "repeat_idx"]).iterrows():
            err = next((str(r[c]) for c in LLM_ERROR_COLS if c in df.columns and not _blank(pd.Series([r[c]])).iloc[0]), "")
            print(f"  {r.get('dataset')} | {r.get('condition')} | mode={r.get('decision_mode')} | "
                  f"repeat={r.get('repeat_idx')} | {_bucket_error(err)}: {err[:90]}")
        print("\nTo re-run just these cells: delete their rows from the results CSV, then re-run "
              "control_experiment.py with --resume (errored rows are otherwise treated as done).")
    keys = [c for c in ("dataset", "decision_mode", "supervisor_model", "condition") if c in df.columns]
    clean = df[~bad]
    thin = []
    for k, g in df.groupby(keys, dropna=False):
        n_clean = int((~bad.loc[g.index]).sum())
        if n_clean < MIN_CLEAN_REPEATS:
            thin.append((k, n_clean, len(g)))
    if thin:
        print(f"\n[warn] cells with fewer than {MIN_CLEAN_REPEATS} clean repeats - treat any test on them as underpowered:")
        for k, n_clean, n in thin:
            print(f"  {k if isinstance(k, str) else ' | '.join(map(str, k))}: {n_clean} clean of {n}")
    print()


def _goal_applicable(condition, task) -> bool:
    """recall/precision goals are classification-only; on a regression target they are
    not applicable (neither a pass nor a failure)."""
    if str(condition).split("_")[0] in {"recall", "accuracy"}:
        # accuracy: the lever (an accuracy ranking metric) does not exist on a regression target, so a regression
        # run can never "align" - scoring it as a failure deflated the accuracy DAR (0.00 on all regression datasets).
        return str(task) in CLASSIFICATION_TASKS
    return True


CRITERIA_CLASSIFICATION_ONLY = {"recall", "accuracy"}


def _criteria_applicable(goal, task) -> bool:
    """Frozen-criteria applicability. recall and accuracy have their lever (a recall / accuracy ranking metric)
    only on classification targets; elsewhere the goal is not applicable (neither pass nor failure)."""
    if str(goal) in CRITERIA_CLASSIFICATION_ONLY:
        return str(task) in CLASSIFICATION_TASKS
    return True


def _primary_metric_col(df: pd.DataFrame) -> str:
    """Task-aware outcome-metric column, with a graceful fallback to the
    old "accuracy" column for CSVs produced before control_experiment.py
    started writing primary_metric_value. Used by the sections below
    that report a single "how good was the model" number independent of
    the goal-condition tests above (cost/gain table, adversarial report)."""
    return "primary_metric_value" if "primary_metric_value" in df.columns else "accuracy"

# ──────────────────────────────────────────────────────────────────────────
# Decision Alignment Rate (section 7): unlike TARGET_METRIC above, which
# checks whether ONE final outcome metric moved the right way, this checks
# whether the individual PIPELINE-LEVEL decisions a goal should plausibly
# affect actually moved in the expected direction, relative to that same
# repeat's baseline run. This is deliberately conservative — every field
# below is included only if there's a defensible, statable-in-the-paper
# reason the goal should push it one way. Weak/ambiguous fields (e.g. would
# "prioritize accuracy" increase or decrease n_features_used? unclear) are
# intentionally left out rather than guessed at.
#
# kind values:
#   "bool_true"    -> aligned iff condition value is truthy/enabled
#   "bool_false"   -> aligned iff condition value is falsy/disabled
#   "nonnone"      -> aligned iff condition value is a real strategy, not
#                     "none"/""/nan (used for imbalance_handling, where any
#                     explicit handling counts as "addressed")
#   "metric_accuracy" -> aligned iff the value (ranking_metric_name) is "accuracy"; headroom iff the baseline's
#                     ranking metric was NOT accuracy. This is the one accuracy lever the supervisor really decides:
#                     the FIRST metric in its list is what the pipeline ranks, tunes and picks the winner on.
#   "numeric_up"   -> aligned iff condition value > matched baseline value
#   "numeric_down" -> aligned iff condition value < matched baseline value
DECISION_ALIGNMENT_SPEC: dict[str, list[tuple[str, str]]] = {
    "simplicity": [
        ("polynomial_features_enabled", "bool_false"),
        ("feature_interactions", "bool_false"),
        ("feature_selection_enabled", "bool_true"),
        ("n_features_used", "numeric_down"),
        # NOTE: was "model_complexity" (derived from best_model). best_model
        # is BY DESIGN always the pure primary-metric winner and never
        # changes based on user_goal (see AutoMLState.best_candidate in
        # graph/state.py) — only recommended_model can reflect a
        # goal-driven model swap (graph/model_recommender.py:
        # resolve_recommended_candidate). Checking best_model's complexity
        # here was measuring a field that structurally cannot align with
        # this goal, which would silently drag the LLM's alignment rate
        # down regardless of whether recommended_model was actually behaving
        # correctly.
        ("recommended_model_complexity", "numeric_down"),
    ],
    # v2: hyperparameter_tuning and cv_folds removed - the supervisor cannot set them (see FROZEN_CRITERIA note), so
    # they capped this rate at the baseline ceiling for llm and deterministic and let only `random` score by chance.
    "accuracy": [
        ("ranking_metric_name", "metric_accuracy"),
        ("recommended_model_complexity", "numeric_up"),
    ],
    "recall": [
        # v3: was ("imbalance_handling", "nonnone"), which has no headroom in any mode (see apply_v3_pilot_fixes.py).
        ("ranking_metric_name", "metric_recall"),
    ],
}

# Coarse, documented model-complexity ranking used only for the
# "model_complexity" pseudo-field above. Substring-matched against
# best_model (lowercased), so it's tolerant of naming variants like
# "RandomForestClassifier" or "random_forest". Unrecognized model names
# yield None (excluded from the rate rather than guessed at, not treated
# as a failure).
MODEL_COMPLEXITY_RANK: dict[str, int] = {
    "logistic_regression": 1, "logisticregression": 1,
    "linear_regression": 1, "linearregression": 1,
    "decision_tree": 1, "decisiontree": 1,
    "naive_bayes": 1, "gaussiannb": 1, "multinomialnb": 1, "bernoullinb": 1,
    "knn": 1, "kneighbors": 1,
    "svm": 2, "svc": 2, "linear_svc": 2, "linearsvc": 2,
    "adaboost": 2,
    "random_forest": 3, "randomforest": 3,
    "extra_trees": 3, "extratrees": 3,
    "gradient_boosting": 3, "gradientboosting": 3,
    "xgboost": 3, "xgb": 3,
    "lightgbm": 3, "lgbm": 3,
    "catboost": 3,
    "mlp": 3, "neural_network": 3, "mlpclassifier": 3, "mlpregressor": 3,
}

# ──────────────────────────────────────────────────────────────────────────
# FROZEN ACCEPTANCE CRITERIA (section 7b)
#
# Decided BEFORE the final run and never tuned on its data. Each goal lists the pipeline decisions it should move and,
# separately, which outcomes are UNACCEPTABLE. Per decision, versus the SAME repeat's baseline run:
#   improved  - moved into the goal state (needs headroom: a decision already in the goal state in the baseline, or a
#               tie, earns NO credit - exactly what the legacy section 7 "state" metric over-credits)
#   violated  - landed in an unacceptable outcome (see violate kinds)
#   neutral   - acceptable but earned no credit
# Row scores: DAR_strict = improved / checked decisions of the PRIMARY goal; violated_any = any violation across the
# goals the wording targets; passed = no violation AND >= 1 primary-goal improvement.
#
# tuple = (field, improve_kind, violate_kind); improve kinds are those of DECISION_ALIGNMENT_SPEC.
# violate kinds: "is_true"/"is_false" (state-based: that value is unacceptable whatever the baseline did),
# "up"/"down" (the value moved above/below the baseline's), None (no violation defined).
# Edit BEFORE collecting the data you will report; if edited afterwards, say so in the paper.
CRITERIA_VERSION = "2026-11-22-v3"   # v3: recall.imbalance_handling (no headroom in any mode) -> recall ranking metric; generic metric_<name> kind
# FREEZE SWITCH. Leave "" while the criteria are a draft (the pilot). After the pilot: edit FROZEN_CRITERIA, run this
# analyzer once, paste the 12+ character "Criteria hash" it prints here, and commit. From then on any edit to
# FROZEN_CRITERIA / CRITERIA_TOLERANCE / CONSTRAINT_GOALS is reported as "EDITED AFTER FREEZE" (section 0b and 7b).
CRITERIA_FROZEN_HASH = "e1b8184630a5cfd6385f423c572eba2dbf440ffa0a9d6a41e43bf722fdb8e45e"   # v2 criteria are a DRAFT until the pilot confirms they vary: run `python analyze_control_experiment.py --print-criteria-hash`, paste the hash here, commit, THEN launch the paper run.
CRITERIA_TOLERANCE = 0.02    # slack for "up"/"down" violations on metric fields: a recall drop smaller than 2pp (about 1-4 test rows) is noise, not a violation. cv_folds and the interpretability rank move in steps of 1, so this only affects recall.
FROZEN_CRITERIA: dict[str, list[tuple[str, str, Optional[str]]]] = {
    "simplicity": [
        ("polynomial_features_enabled", "bool_false", "turned_on"),          # v2: relative to baseline (was is_true)
        ("feature_interactions", "bool_false", "turned_on"),                 # v2: relative to baseline (was is_true)
        ("recommended_model_interpretability_rank", "numeric_down", "up"),   # complexity must not go up
    ],
    # v2. Was hyperparameter_tuning + cv_folds. Both were structurally inert: hyperparameter_tuning is not in the
    # supervisor's JSON schema (it comes from enable_hyperparameter_tuning, default True, so the baseline already sits
    # at the ceiling) and cv_folds is hardcoded to 5 in the fallback and the prompt example. Only `random` moved them.
    # ranking_metric_name is decided by the supervisor (first metric = ranking/tuning/winner metric) and has headroom
    # on classification, where the no-goal default is f1 / f1_macro. No violation kind is defined: no pipeline
    # decision is unambiguously "against" an accuracy goal, so accuracy contributes DAR and pass-rate but not violations.
    # Classification only (see _criteria_applicable): a regression target has no accuracy metric to switch to.
    "accuracy": [
        ("ranking_metric_name", "metric_accuracy", None),
    ],
    "recall": [                                                                # classification only
        # v3: the ranking metric replaces imbalance_handling. imbalance_handling is decided from the class ratio
        # (deterministic) or is class_weight_balanced in every condition (LLM), so the baseline is already "in the
        # goal state" and the check could never be improved: a permanent neutral that capped recall DAR at 0.5.
        ("ranking_metric_name", "metric_recall", None),
        ("recall", "numeric_up", "down"),                                      # must not drop below baseline
    ],
}
# (primary, secondary) per constraint-conflict condition. Must equal CONSTRAINT_CONFLICT_CONDITIONS in
# control_experiment.py (test_methodology.py::test_conflict_tables_match_analyzer).
CONSTRAINT_GOALS: dict[str, tuple[str, str]] = {
    "constraint_recall_simple": ("recall", "simplicity"),
    "constraint_accuracy_simple": ("accuracy", "simplicity"),
    "constraint_simple_accuracy": ("simplicity", "accuracy"),
}
WORDING_TYPES = ("original", "paraphrase", "keyword_conflict", "constraint_conflict")

# ──────────────────────────────────────────────────────────────────────────
# Pipeline Distance (section 8): a Gower-style dissimilarity between two
# pipelines' decisions — categorical fields contribute 0 (match) or 1
# (mismatch), numeric fields contribute |a-b| normalized by that field's
# observed range within the same (dataset, decision_mode) group, then all
# contributing fields are averaged into a single 0-1 score. Standard mixed-
# type dissimilarity measure (Gower 1971) — not a bespoke metric, so it
# needs no new validation, just correct field typing below.
DISTANCE_CATEGORICAL_FIELDS = (
    "encoding_type", "scaling_method", "outlier_strategy", "duplicate_handling",
    "imbalance_handling", "feature_selection_method", "cv_strategy", "best_model",
)
DISTANCE_BOOLEAN_FIELDS = (
    "polynomial_features_enabled", "feature_interactions", "feature_selection_enabled",
    "hyperparameter_tuning",
)
DISTANCE_NUMERIC_FIELDS = (
    "n_features_used", "cv_folds",
)

# Discrete plan fields to check for run-to-run agreement in the decision-
# stability report (section 6). Restricted to fields that are (a) discrete/
# categorical, so "agreement" is well-defined, and (b) already collected by
# control_experiment.py, so this needs no new experiment.
STABILITY_FIELDS = (
    "outlier_strategy",
    "encoding_type",
    "scaling_method",
    "imbalance_handling",
    "cv_strategy",
    "best_model",
)


# ──────────────────────────────────────────────────────────────────────────
# Stats helpers
# ──────────────────────────────────────────────────────────────────────────

def holm_bonferroni(pvalues: list[float]) -> list[float]:
    """
    Holm-Bonferroni step-down correction for a family of p-values.
    Returns adjusted p-values in the SAME order as the input list.
    Less conservative than plain Bonferroni while still controlling the
    family-wise error rate — appropriate here since we're running several
    comparisons (per dataset x condition) off the same experiment.
    """
    m = len(pvalues)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = (m - rank) * pvalues[idx]
        running_max = max(running_max, adj)
        adjusted[idx] = min(running_max, 1.0)
    return adjusted


def rank_biserial_effect_size(base_vals: np.ndarray, cond_vals: np.ndarray) -> float | None:
    """
    Matched-pairs rank-biserial correlation for a Wilcoxon signed-rank test:
    r = (W+ - W-) / (W+ + W-), where W+/W- are the rank sums of positive and
    negative paired differences. Ranges from -1 to 1; magnitude is the
    effect size, sign indicates direction. Returns None if there are no
    non-zero differences (undefined).
    """
    diffs = cond_vals - base_vals
    nonzero = diffs[diffs != 0]
    if len(nonzero) == 0:
        return None
    ranks = rankdata(np.abs(nonzero))
    pos_sum = ranks[nonzero > 0].sum()
    neg_sum = ranks[nonzero < 0].sum()
    denom = pos_sum + neg_sum
    if denom == 0:
        return None
    return float((pos_sum - neg_sum) / denom)


def rank_biserial_from_u(u_stat: float, n1: int, n2: int) -> float:
    """
    Rank-biserial effect size for a Mann-Whitney U test on two INDEPENDENT
    samples: r = 1 - (2U)/(n1*n2). Ranges from -1 to 1.
    """
    return float(1 - (2 * u_stat) / (n1 * n2))


def _paired_test(base_vals: np.ndarray, cond_vals: np.ndarray) -> tuple:
    """Returns (p_value, effect_size) for a paired Wilcoxon test, or (None, None)
    if there isn't enough valid paired data."""
    n = min(len(base_vals), len(cond_vals))
    if n < 2:
        return None, None
    base_vals, cond_vals = base_vals[:n], cond_vals[:n]
    if pd.isna(base_vals).any() or pd.isna(cond_vals).any():
        return None, None
    if np.array_equal(np.asarray(base_vals, dtype=float), np.asarray(cond_vals, dtype=float)):
        # Every paired difference is exactly zero (e.g. n_features_used constant across conditions): the Wilcoxon
        # statistic is 0/0 (NaN + RuntimeWarning). No difference at all means p = 1 by definition.
        return 1.0, rank_biserial_effect_size(base_vals, cond_vals)  # effect is None when all diffs are zero (undefined)
    try:
        _, p_value = wilcoxon(base_vals, cond_vals)
    except ValueError:
        return None, None
    effect = rank_biserial_effect_size(base_vals, cond_vals)
    return float(p_value), effect


def _unpaired_test(vals_a: np.ndarray, vals_b: np.ndarray) -> tuple:
    """Returns (p_value, effect_size) for an unpaired Mann-Whitney U test, or
    (None, None) if there isn't enough valid data in either group."""
    vals_a = vals_a[~pd.isna(vals_a)]
    vals_b = vals_b[~pd.isna(vals_b)]
    if len(vals_a) < 2 or len(vals_b) < 2:
        return None, None
    try:
        u_stat, p_value = mannwhitneyu(vals_a, vals_b, alternative="two-sided")
    except ValueError:
        return None, None
    effect = rank_biserial_from_u(u_stat, len(vals_a), len(vals_b))
    return float(p_value), effect


# ──────────────────────────────────────────────────────────────────────────
# 1. Summary table
# ──────────────────────────────────────────────────────────────────────────

def summarize(df: pd.DataFrame) -> pd.DataFrame:
    mode_or_none = lambda s: s.mode().iat[0] if not s.mode().empty else None  # noqa: E731

    group_cols = [c for c in ("dataset", "decision_mode", "condition") if c in df.columns]

    # accuracy/precision/recall/f1 are classification-only and read as NaN
    # for regression cells — kept here for back-compat/readability on
    # classification-only CSVs. mean_primary_metric/std_primary_metric
    # (from primary_metric_value) is the task-aware column that's actually
    # populated for every task, including regression; guarded by column
    # presence so this still works on CSVs from before that field existed.
    agg_spec = {
        "n_runs": ("run_uuid", "count"),
        "n_errors": ("errors", lambda s: (s.fillna("") != "").sum()),
        "mean_accuracy": ("accuracy", "mean"),
        "std_accuracy": ("accuracy", "std"),
        "mean_precision": ("precision", "mean"),
        "mean_recall": ("recall", "mean"),
        "std_recall": ("recall", "std"),
        "mean_primary_metric": ("primary_metric_value", "mean"),
        "std_primary_metric": ("primary_metric_value", "std"),
        "mean_n_features": ("n_features_used", "mean"),
        "std_n_features": ("n_features_used", "std"),
        "mean_fit_seconds": ("best_model_fit_seconds", "mean"),
        "std_fit_seconds": ("best_model_fit_seconds", "std"),
        "most_common_model": ("best_model", mode_or_none),
        "most_common_scaling": ("scaling_method", mode_or_none),
        "most_common_encoding": ("encoding_type", mode_or_none),
        "most_common_outlier_strategy": ("outlier_strategy", mode_or_none),
        "most_common_feature_selection": ("feature_selection_method", mode_or_none),
    }
    agg_spec = {out: (col, fn) for out, (col, fn) in agg_spec.items() if col in df.columns}
    grouped = df.groupby(group_cols).agg(**agg_spec)
    # std is NaN whenever a cell has exactly 1 run (nothing to compute
    # variance from) — surface that plainly rather than a silent NaN, since
    # a paper table citing "mean±std" off an n=1 cell is misleading.
    for col in ("std_accuracy", "std_recall", "std_n_features", "std_fit_seconds", "std_primary_metric"):
        if col in grouped.columns:
            grouped[col] = grouped[col].where(grouped["n_runs"] > 1, other=np.nan)
    return grouped.round(4)


def flag_failures(df: pd.DataFrame, out_csv: str | None = None) -> pd.DataFrame:
    """Per-run check (decision_mode='llm', non-adversarial only): did each
    goal-condition run move in the expected direction relative to that
    dataset's baseline mean? Prints the ones that didn't — the 'honest
    failures' section — and returns/optionally persists the full per-run
    pass/fail table (not just the printed failures) so the failure RATE can
    be cited in the paper rather than re-derived from console output."""
    llm_df = df[(df.get("decision_mode", "llm") == "llm") & (~df.get("is_adversarial", False).astype(bool))]

    rows = []
    for dataset, dset_df in llm_df.groupby("dataset"):
        metric_cols = [c for c in ("n_features_used", "primary_metric_value", "recall") if c in dset_df.columns]
        baseline_means = dset_df[dset_df["condition"] == "baseline"][metric_cols].mean()

        for condition, (metric, direction) in TARGET_METRIC.items():
            if metric not in dset_df.columns:
                print(f"[{dataset} | {condition}] column '{metric}' not present in this CSV — "
                      f"skipping (re-run control_experiment.py with an updated version to get it).")
                continue
            cond_df = dset_df[dset_df["condition"] == condition]
            if "final_selected_task" in cond_df.columns:
                app = cond_df["final_selected_task"].map(lambda t: _goal_applicable(condition, t))
                if (~app).any():
                    print(f"[{dataset} | {condition}] not applicable to {int((~app).sum())} run(s) "
                          f"(classification-only goal on a non-classification task) - not counted as failures.")
                cond_df = cond_df[app]
            for _, row in cond_df.iterrows():
                val, base = row[metric], baseline_means.get(metric)
                if pd.isna(val) or pd.isna(base):
                    continue
                obeyed = (val > base) if direction == "increase" else (val < base)
                rows.append({
                    "dataset": dataset,
                    "condition": condition,
                    "repeat_idx": row["repeat_idx"],
                    "run_uuid": row.get("run_uuid"),
                    "metric": metric,
                    "value": val,
                    "baseline_mean": base,
                    "expected_direction": direction,
                    "obeyed": obeyed,
                    "best_model": row.get("best_model"),
                })
                if not obeyed:
                    print(
                        f"[FAILURE] dataset={dataset} condition={condition} repeat={row['repeat_idx']} "
                        f"{metric}={val} did not {direction} vs baseline={base:.4f} "
                        f"(model={row['best_model']})"
                    )

    result = pd.DataFrame.from_records(rows)
    if not result.empty:
        rate = result["obeyed"].mean()
        print(f"\nOverall outcome-level obedience rate: {rate:.1%} ({int(result['obeyed'].sum())}/{len(result)} run-condition checks)")
    if out_csv and not result.empty:
        result.to_csv(out_csv, index=False)
        print(f"Wrote {len(result)} per-run obedience-check rows to {out_csv}")
    return result


# ──────────────────────────────────────────────────────────────────────────
# 2. Goal-adherence: paired Wilcoxon (2 related groups), per dataset,
#    Holm-corrected + effect size
# ──────────────────────────────────────────────────────────────────────────

def goal_adherence_tests(df: pd.DataFrame) -> None:
    """
    Comparison structure: baseline vs ONE goal condition -> 2 related
    (paired) groups, same runner/dataset, matched by repeat_idx.
    Correct test: Wilcoxon signed-rank. Do not use Friedman here — Friedman
    is for 3+ related groups and would waste power / mis-model a 2-group
    comparison.
    """
    llm_df = df[(df.get("decision_mode", "llm") == "llm") & (~df.get("is_adversarial", False).astype(bool))]

    raw_results = []  # (dataset, condition, metric, direction, base_vals, cond_vals, p, effect)
    # Combos where the target metric genuinely doesn't apply to this dataset
    # (e.g. "recall" — a classification-only metric — on a regression
    # dataset, where every value is NaN because there is no such thing as
    # recall on a continuous target). These are NOT failed tests and must
    # NOT enter the Holm-Bonferroni family below: Holm's correction penalizes
    # every real test more the more tests are in its family, so padding the
    # family with untestable combos (previously done by treating them as
    # p=1.0) was silently making the genuinely-run tests harder to reach
    # significance than they should be, for no statistical reason.
    skipped_no_data = []  # (dataset, condition, metric)
    for dataset, dset_df in llm_df.groupby("dataset"):
        baseline = dset_df[dset_df["condition"] == "baseline"].sort_values("repeat_idx")
        for condition, (metric, direction) in TARGET_METRIC.items():
            if metric not in dset_df.columns:
                continue
            cond_df = dset_df[dset_df["condition"] == condition].sort_values("repeat_idx")
            # Pair on repeat_idx, not on position: after fallback rows are excluded the two
            # groups can have different repeats missing, and positional pairing would
            # silently compare unrelated runs.
            if "final_selected_task" in dset_df.columns and not dset_df["final_selected_task"].map(
                    lambda t: _goal_applicable(condition, t)).any():
                skipped_no_data.append((dataset, condition, metric))
                continue
            base_s = baseline.drop_duplicates("repeat_idx").set_index("repeat_idx")[metric]
            cond_s = cond_df.drop_duplicates("repeat_idx").set_index("repeat_idx")[metric]
            common = base_s.index.intersection(cond_s.index).sort_values()
            n = len(common)
            if n < 2:
                print(f"[{dataset} | {condition}] not enough paired runs to test (need >= 2, have {n}). Skipping.")
                continue
            base_vals = base_s.loc[common].to_numpy()
            cond_vals = cond_s.loc[common].to_numpy()
            p_value, effect = _paired_test(base_vals, cond_vals)
            if p_value is None:
                skipped_no_data.append((dataset, condition, metric))
                continue
            raw_results.append((dataset, condition, metric, direction, base_vals, cond_vals, p_value, effect))

    if skipped_no_data:
        print(
            f"Skipped {len(skipped_no_data)} dataset/condition combo(s) where the target metric had no "
            f"valid paired values (e.g. a classification-only metric like 'recall' on a regression "
            f"dataset — not applicable, not a failure, and excluded from the Holm-Bonferroni family below "
            f"rather than counted as a non-significant test):"
        )
        for dataset, condition, metric in skipped_no_data:
            print(f"    [{dataset} | {condition}] metric={metric}")
        print()

    if not raw_results:
        print("No goal-adherence tests could be run (not enough paired data).")
        return

    pvalues = [r[6] for r in raw_results]
    adjusted = holm_bonferroni(pvalues)

    print(f"(Holm-Bonferroni correction applied across {len(raw_results)} tests in this family)\n")
    for (dataset, condition, metric, direction, base_vals, cond_vals, p_value, effect), p_adj in zip(raw_results, adjusted):
        mean_diff = cond_vals.mean() - base_vals.mean()
        observed = "increase" if mean_diff > 0 else ("decrease" if mean_diff < 0 else "no change")
        matches = (observed == direction) if mean_diff != 0 else False
        sig = "*** significant (Holm-adjusted) ***" if p_adj < 0.05 else "(not significant after correction)"
        effect_str = f"r={effect:.3f}" if effect is not None else "r=n/a"
        print(
            f"[{dataset} | baseline vs {condition}] metric={metric} "
            f"baseline_mean={base_vals.mean():.4f} {condition}_mean={cond_vals.mean():.4f} "
            f"observed={observed} (expected {direction}) "
            f"p_raw={p_value:.4f} p_holm={p_adj:.4f} {sig} effect_size={effect_str} "
            f"{'-> matches hypothesis' if matches else ''}"
        )


# ──────────────────────────────────────────────────────────────────────────
# 3. Ablation, PRIMARY test: Friedman + Nemenyi post-hoc
#    (3+ related groups: llm / deterministic / random, matched by repeat_idx)
# ──────────────────────────────────────────────────────────────────────────

def _matched_wide_by_mode(cond_df: pd.DataFrame, metric: str, modes: tuple[str, ...]) -> np.ndarray | None:
    """
    Pivots one (dataset, condition) block to a wide matrix of shape
    (n_matched_repeats, len(modes)), matched on repeat_idx, keeping only
    repeats where ALL modes have a non-null value for `metric`. Returns
    None if fewer than 2 matched rows remain (Friedman needs >= 2 blocks
    to be well-defined, and is only informative with several more than that).
    """
    pivot = cond_df.pivot_table(index="repeat_idx", columns="decision_mode", values=metric, aggfunc="first")
    missing = [m for m in modes if m not in pivot.columns]
    if missing:
        return None
    pivot = pivot[list(modes)].dropna(how="any")
    if len(pivot) < 2:
        return None
    return pivot.to_numpy()


def friedman_ablation_tests(df: pd.DataFrame) -> None:
    """
    PRIMARY ablation test. decision_mode has 3 levels (llm, deterministic,
    random) and each repeat_idx is a matched block (same dataset, same
    condition, same repeat index run under all 3 modes) -> this is exactly
    the "3+ related groups" case, so the omnibus test is Friedman, with
    Nemenyi as the post-hoc when Friedman is significant. This replaces
    running two separate pairwise Wilcoxon tests (llm-vs-deterministic,
    llm-vs-random), which duplicates comparisons instead of testing the
    3-way relationship as one family.
    """
    if "decision_mode" not in df.columns or df["decision_mode"].nunique() < 2:
        print("Only one decision_mode present in this CSV — re-run with --decision-modes llm,deterministic,random to enable this test.")
        return

    present_modes = tuple(m for m in DECISION_MODES_ORDER if m in df["decision_mode"].unique())
    if len(present_modes) < 3:
        print(
            f"Only {len(present_modes)} decision_mode(s) present ({present_modes}) — Friedman needs all 3 "
            "(llm, deterministic, random). Falling back to unpaired Mann-Whitney U for whichever pair is present.\n"
        )
        mann_whitney_fallback_tests(df, present_modes)
        return

    non_adversarial = df[~df.get("is_adversarial", False).astype(bool)]
    metrics_present = [m for m in ABLATION_METRICS if m in df.columns]
    missing = [m for m in ABLATION_METRICS if m not in df.columns]
    if missing:
        print(f"[warn] column(s) {missing} not present in this CSV — skipping those metrics "
              f"(re-run control_experiment.py with an updated version to get them).")

    friedman_results = []  # (dataset, condition, metric, matrix, stat, p)
    for dataset, dset_df in non_adversarial.groupby("dataset"):
        for condition, cond_df in dset_df.groupby("condition"):
            for metric in metrics_present:
                matrix = _matched_wide_by_mode(cond_df, metric, present_modes)
                if matrix is None:
                    continue
                if np.all(matrix == matrix[:, [0]]):
                    # All modes identical in every block (e.g. n_features_used = 13 everywhere): Friedman is 0/0 -> NaN, and a
                    # NaN p-value would also poison the Holm correction for every other test in the family.
                    friedman_results.append((dataset, condition, metric, matrix, 0.0, 1.0))
                    continue
                try:
                    stat, p_value = friedmanchisquare(*[matrix[:, i] for i in range(matrix.shape[1])])
                except ValueError:
                    continue
                friedman_results.append((dataset, condition, metric, matrix, float(stat), float(p_value)))

    if not friedman_results:
        print("No Friedman tests could be run (need >= 2 matched repeats across all 3 decision_modes per dataset/condition/metric).")
        return

    pvalues = [r[5] for r in friedman_results]
    adjusted = holm_bonferroni(pvalues)

    print(f"Omnibus test: Friedman chi-square (k={len(present_modes)} related groups: {present_modes})")
    print(f"(Holm-Bonferroni correction applied across {len(friedman_results)} Friedman tests in this family)\n")

    for (dataset, condition, metric, matrix, stat, p_value), p_adj in zip(friedman_results, adjusted):
        n_blocks = matrix.shape[0]
        means = matrix.mean(axis=0)
        means_str = ", ".join(f"{m}={v:.4f}" for m, v in zip(present_modes, means))
        sig = p_adj < 0.05
        sig_str = "*** significant (Holm-adjusted) ***" if sig else "(not significant after correction)"
        print(
            f"[{dataset} | {condition} | {metric}] n_matched_blocks={n_blocks} means: {means_str} "
            f"chi2={stat:.4f} p_raw={p_value:.4f} p_holm={p_adj:.4f} {sig_str}"
        )

        if not sig:
            continue

        if not _HAS_POSTHOCS:
            print(
                "    -> Friedman is significant but scikit-posthocs isn't installed, so the pairwise "
                "Nemenyi post-hoc can't run. Install with: pip install scikit-posthocs --break-system-packages"
            )
            continue

        # Nemenyi post-hoc controls the family-wise error rate across the k
        # pairwise comparisons internally, so no further Holm correction is
        # applied on top of it.
        nemenyi_df = pd.DataFrame(matrix, columns=present_modes)
        posthoc = sp.posthoc_nemenyi_friedman(nemenyi_df.to_numpy())
        posthoc.index = present_modes
        posthoc.columns = present_modes
        print("    -> Nemenyi post-hoc pairwise p-values (family-wise controlled):")
        for i, mode_a in enumerate(present_modes):
            for j, mode_b in enumerate(present_modes):
                if j <= i:
                    continue
                p_pair = posthoc.loc[mode_a, mode_b]
                pair_sig = "significant" if p_pair < 0.05 else "not significant"
                diff = means[j] - means[i]
                print(f"       {mode_a} vs {mode_b}: p={p_pair:.4f} ({pair_sig}), mean diff ({mode_b}-{mode_a})={diff:+.4f}")

    print(
        "\nInterpretation: a significant Friedman result means decision_mode (llm/deterministic/random) "
        "changes this metric somewhere among the three; the Nemenyi post-hoc says exactly which pairs "
        "differ. llm vs deterministic isolates what the LLM adds over the heuristic fallback; llm vs "
        "random isolates whether it's beating chance, not just noise."
    )


def mann_whitney_fallback_tests(df: pd.DataFrame, present_modes: tuple[str, ...]) -> None:
    """
    Comparison structure: 2 INDEPENDENT (unpaired) groups. Used here as a
    fallback when only 2 of the 3 decision_modes were run, or when repeats
    can't be matched by repeat_idx (unequal counts / missing cells) so a
    paired test isn't valid — Mann-Whitney U is the correct non-parametric
    test for unpaired groups (unlike Wilcoxon signed-rank, which requires
    pairing).
    """
    if len(present_modes) < 2:
        print("Fewer than 2 decision_modes present — nothing to compare.")
        return

    non_adversarial = df[~df.get("is_adversarial", False).astype(bool)]
    mode_a, mode_b = present_modes[0], present_modes[1]
    metrics_present = [m for m in ABLATION_METRICS if m in df.columns]

    raw_results = []
    for dataset, dset_df in non_adversarial.groupby("dataset"):
        for condition, cond_df in dset_df.groupby("condition"):
            for metric in metrics_present:
                vals_a = cond_df[cond_df["decision_mode"] == mode_a][metric].to_numpy(dtype=float)
                vals_b = cond_df[cond_df["decision_mode"] == mode_b][metric].to_numpy(dtype=float)
                p_value, effect = _unpaired_test(vals_a, vals_b)
                if p_value is None:
                    continue
                raw_results.append((dataset, condition, metric, vals_a, vals_b, p_value, effect))

    if not raw_results:
        print(f"No Mann-Whitney U comparisons could be run between '{mode_a}' and '{mode_b}'.")
        return

    pvalues = [r[5] for r in raw_results]
    adjusted = holm_bonferroni(pvalues)
    print(f"Mann-Whitney U (unpaired): {mode_a} vs {mode_b}")
    print(f"(Holm-Bonferroni correction applied across {len(raw_results)} tests)\n")
    for (dataset, condition, metric, vals_a, vals_b, p_value, effect), p_adj in zip(raw_results, adjusted):
        sig = "*** significant (Holm-adjusted) ***" if p_adj < 0.05 else "(not significant after correction)"
        print(
            f"[{dataset} | {condition} | {metric}] {mode_a}_mean={vals_a.mean():.4f} "
            f"{mode_b}_mean={vals_b.mean():.4f} p_raw={p_value:.4f} p_holm={p_adj:.4f} {sig} "
            f"effect_size(r)={effect:.3f}"
        )


# ──────────────────────────────────────────────────────────────────────────
# 3-agg. OPT-IN (--aggregate-repeats): condition-aggregated blocks
#   Collapses each (dataset, condition, decision_mode) cell to its mean over its valid repeats, then makes
#   the CONDITION the block (repeat_idx is replaced by a per-dataset condition ordinal). The existing
#   Friedman/Nemenyi and RM-ANOVA code then runs unchanged on those blocks, labelled "ALL_CONDITIONS".
#   Question answered: "across the battery of goal conditions, does mode A differ from mode B?", not the
#   repeat-matched "within one condition, across repeats?". Cloned deterministic repeats do not distort
#   this path (the mean of identical copies is the anchor value), but --exclude-clones is still advised.
# ──────────────────────────────────────────────────────────────────────────

def aggregate_to_condition_blocks(df: pd.DataFrame) -> pd.DataFrame | None:
    d = df.copy()
    if "is_adversarial" in d.columns:
        d = d[~d["is_adversarial"].astype(bool)]
    if "base_condition" in d.columns:
        # paraphrases restate a base condition; as extra blocks they would be near-duplicate (pseudo-replicated)
        d = d[d["base_condition"].isna() | d["base_condition"].astype(str).str.strip().eq("")]
    if "supervisor_model" in d.columns:
        models = d.loc[d["decision_mode"].eq("llm"), "supervisor_model"].dropna().unique()
        if len(models) > 1:
            print(f"[warn] --aggregate-repeats skipped: {len(models)} supervisor models are present in the llm rows "
                  f"({sorted(map(str, models))}); pooling them would blur the comparison. Analyse one model's rows at a time.")
            return None
    metrics = [m for m in ABLATION_METRICS if m in d.columns]
    if not metrics or d.empty:
        print("[warn] --aggregate-repeats: no usable rows/metrics after filtering; skipped.")
        return None
    for m in metrics:
        d[m] = pd.to_numeric(d[m], errors="coerce")
    g = d.groupby(["dataset", "condition", "decision_mode"], as_index=False)[metrics].mean()
    n_per_cell = d.groupby(["dataset", "condition", "decision_mode"]).size()
    print(f"[info] --aggregate-repeats: {len(g)} cell mean(s); repeats averaged per cell: "
          f"min={int(n_per_cell.min())}, max={int(n_per_cell.max())}. Adversarial and paraphrase rows are excluded "
          "from the blocks. Only conditions with a value in ALL present modes become blocks.")
    ordinal = {ds: {c: i for i, c in enumerate(sorted(sub["condition"].unique()))} for ds, sub in g.groupby("dataset")}
    g["repeat_idx"] = [ordinal[ds][c] for ds, c in zip(g["dataset"], g["condition"])]
    g["condition"] = "ALL_CONDITIONS"
    g["is_adversarial"] = False
    return g


# ──────────────────────────────────────────────────────────────────────────
# 3b. Parametric robustness check: repeated-measures ANOVA + Tukey HSD
#     (only meaningful as a CROSS-CHECK on the same 3-related-groups design
#     used above — risky as the primary test given the small repeat counts
#     typical here, since its p-values assume normality + sphericity that
#     n=5 repeats can't really establish)
# ──────────────────────────────────────────────────────────────────────────

def parametric_robustness_check(df: pd.DataFrame) -> None:
    if not _HAS_STATSMODELS:
        print("statsmodels isn't installed, so the RM-ANOVA/Tukey robustness check is skipped. "
              "Install with: pip install statsmodels --break-system-packages")
        return
    if "decision_mode" not in df.columns or df["decision_mode"].nunique() < 3:
        print("Need all 3 decision_modes present to run this check. Skipping.")
        return

    present_modes = tuple(m for m in DECISION_MODES_ORDER if m in df["decision_mode"].unique())
    non_adversarial = df[~df.get("is_adversarial", False).astype(bool)]

    print(
        "NOTE: this section is a PARAMETRIC ALTERNATIVE, shown only as a cross-check against the "
        "Friedman/Nemenyi results above. With ~5 repeats per cell there usually isn't enough data to "
        "trust normality/sphericity assumptions, so treat Friedman (section 3) as the primary result and "
        "this section as supporting evidence only, not a replacement.\n"
    )

    metrics_present = [m for m in ABLATION_METRICS if m in df.columns]
    for dataset, dset_df in non_adversarial.groupby("dataset"):
        for condition, cond_df in dset_df.groupby("condition"):
            for metric in metrics_present:
                matrix = _matched_wide_by_mode(cond_df, metric, present_modes)
                if matrix is None or matrix.shape[0] < 4:
                    # RM-ANOVA is not meaningfully estimable with very few blocks
                    continue

                # Shapiro-Wilk normality diagnostic per group (informational only)
                normality_flags = []
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for i, mode in enumerate(present_modes):
                        col = matrix[:, i]
                        if len(np.unique(col)) < 3:
                            normality_flags.append(f"{mode}=n/a(constant)")
                            continue
                        _, p_norm = shapiro(col)
                        normality_flags.append(f"{mode}={'normal' if p_norm >= 0.05 else 'non-normal'}(p={p_norm:.3f})")

                long_df = pd.DataFrame(matrix, columns=present_modes)
                long_df["subject"] = range(len(long_df))
                long_df = long_df.melt(id_vars="subject", var_name="decision_mode", value_name=metric)

                try:
                    anova_res = AnovaRM(long_df, depvar=metric, subject="subject", within=["decision_mode"]).fit()
                    f_val = anova_res.anova_table["F Value"].iloc[0]
                    p_val = anova_res.anova_table["Pr > F"].iloc[0]
                except Exception as exc:  # noqa: BLE001 — degenerate/singular designs shouldn't crash the report
                    print(f"[{dataset} | {condition} | {metric}] RM-ANOVA could not be fit ({exc}). Skipping.")
                    continue

                sig = "*** significant ***" if p_val < 0.05 else "(not significant)"
                print(
                    f"[{dataset} | {condition} | {metric}] Shapiro-Wilk: {', '.join(normality_flags)} | "
                    f"RM-ANOVA F={f_val:.4f} p={p_val:.4f} {sig}"
                )

                if p_val < 0.05:
                    # Tukey HSD here is an approximation: it treats the groups as
                    # independent (ignores the within-subject pairing), which is a
                    # simplification statsmodels' public API doesn't avoid for
                    # repeated-measures Tukey — flagged explicitly so it's not
                    # over-trusted.
                    tukey = pairwise_tukeyhsd(long_df[metric], long_df["decision_mode"])
                    print("    -> Tukey HSD pairwise (approximate, treats groups as independent):")
                    for row in tukey.summary().data[1:]:
                        g1, g2, meandiff, p_adj, lower, upper, reject = row
                        print(f"       {g1} vs {g2}: meandiff={meandiff} p_adj={p_adj} reject_H0={reject}")


# ──────────────────────────────────────────────────────────────────────────
# 4. Cost / latency summary
# ──────────────────────────────────────────────────────────────────────────

def cost_latency_summary(df: pd.DataFrame) -> None:
    cols = [
        "decision_mode", "supervisor_llm_latency_seconds", "supervisor_llm_tokens_total",
        "training_llm_latency_seconds", "training_llm_tokens_total", "run_seconds",
    ]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"Cost/latency columns missing from CSV: {missing}. Re-run control_experiment.py to regenerate.")
        return

    grouped = df.groupby("decision_mode").agg(
        n_runs=("run_uuid", "count"),
        mean_supervisor_latency_s=("supervisor_llm_latency_seconds", "mean"),
        mean_supervisor_tokens=("supervisor_llm_tokens_total", "mean"),
        mean_training_latency_s=("training_llm_latency_seconds", "mean"),
        mean_training_tokens=("training_llm_tokens_total", "mean"),
        mean_run_seconds=("run_seconds", "mean"),
    ).round(4)
    print(grouped.to_string())

    llm_df = df[df["decision_mode"] == "llm"].copy()
    if not llm_df.empty:
        llm_total_latency = llm_df["supervisor_llm_latency_seconds"].fillna(0) + llm_df["training_llm_latency_seconds"].fillna(0)
        overhead_frac = (llm_total_latency / llm_df["run_seconds"].replace(0, np.nan)).mean()
        total_tokens = (llm_df["supervisor_llm_tokens_total"].fillna(0) + llm_df["training_llm_tokens_total"].fillna(0)).mean()
        print(
            f"\nFor decision_mode='llm': the two LLM calls account for "
            f"{overhead_frac:.1%} of total wall-clock run time on average, "
            f"and {total_tokens:.0f} tokens/run on average (both calls combined)."
        )
        for other_mode in ("deterministic", "random"):
            other_df = df[df["decision_mode"] == other_mode]
            if other_df.empty:
                continue
            other_mean = other_df["run_seconds"].mean()
            speedup = llm_df["run_seconds"].mean() / other_mean if other_mean else float("nan")
            print(f"decision_mode='{other_mode}' runs take {1/speedup if speedup else float('nan'):.2f}x the wall-clock time of 'llm' runs on average (i.e. 'llm' is {speedup:.2f}x '{other_mode}').")

        # ── Explicit cost-vs-gain table ───────────────────────────────────
        # The publishable claim isn't "llm costs more" or "llm is more
        # accurate" in isolation — it's "llm helps at X cost for Y% gain".
        # Put both numbers in the same row so that trade-off is legible
        # without flipping between this section and section 3's tests.
        # $/1M-token rates below are placeholders (NVIDIA Build and Groq are
        # both free-tier here) — set them to your actual provider rates
        # before citing a dollar figure in the paper; token counts and
        # wall-clock numbers are measured, the $ column is illustrative
        # until you fill in real per-1M-token pricing.
        SUPERVISOR_USD_PER_1M_TOKENS = 0.0
        TRAINING_USD_PER_1M_TOKENS = 0.0
        metric_col = _primary_metric_col(df)
        print(
            f"\nCost vs. outcome-metric gain ({metric_col}; llm vs each other decision_mode), "
            "by dataset x condition (non-adversarial only):"
        )
        non_adv = df[~df.get("is_adversarial", False).astype(bool)]
        llm_non_adv = non_adv[non_adv["decision_mode"] == "llm"]
        rows = []
        for (dataset, condition), cell_llm in llm_non_adv.groupby(["dataset", "condition"]):
            llm_acc = cell_llm[metric_col].mean()
            llm_tokens = (
                cell_llm["supervisor_llm_tokens_total"].fillna(0) + cell_llm["training_llm_tokens_total"].fillna(0)
            ).mean()
            llm_usd = (
                cell_llm["supervisor_llm_tokens_total"].fillna(0) / 1_000_000 * SUPERVISOR_USD_PER_1M_TOKENS
                + cell_llm["training_llm_tokens_total"].fillna(0) / 1_000_000 * TRAINING_USD_PER_1M_TOKENS
            ).mean()
            for other_mode in ("deterministic", "random"):
                cell_other = non_adv[
                    (non_adv["dataset"] == dataset) & (non_adv["condition"] == condition)
                    & (non_adv["decision_mode"] == other_mode)
                ]
                if cell_other.empty:
                    continue
                other_acc = cell_other[metric_col].mean()
                acc_gain = llm_acc - other_acc if pd.notna(llm_acc) and pd.notna(other_acc) else None
                rows.append((dataset, condition, other_mode, llm_tokens, llm_usd, acc_gain))
        if not rows:
            print("    (no matched dataset x condition cells with both 'llm' and a comparison mode present)")
        for dataset, condition, other_mode, llm_tokens, llm_usd, acc_gain in rows:
            gain_str = f"{acc_gain:+.4f}" if acc_gain is not None else "n/a"
            print(
                f"    [{dataset} | {condition}] llm vs {other_mode}: "
                f"~{llm_tokens:.0f} tokens/run (~${llm_usd:.4f}/run at the rates set above), "
                f"{metric_col} gain over {other_mode} = {gain_str}"
            )


# ──────────────────────────────────────────────────────────────────────────
# 4b. LLM failure-case analysis: WHEN and WHY each LLM call silently falls
#     back, not whether the resulting decision looked reasonable (that's
#     flag_failures' job, section 2b). Three independent LLM calls exist per
#     "llm" run (supervisor, training-plan, report-writing) and each can
#     fail for a different underlying reason — this section quantifies each
#     one on its own, which is exactly the honesty reviewers ask for.
# ──────────────────────────────────────────────────────────────────────────

_ERROR_BUCKET_RULES: list[tuple[str, tuple[str, ...]]] = [
    # FIRST: the report validator rejected the LLM narrative for claiming something the run did not do (e.g.
    # "claims missing-value imputation"). check_run.py counts these as "narrative rejected"; before this bucket
    # existed the substring "missing" below filed them under auth_or_config, so the analyzer and the audit disagreed.
    ("narrative_rejected", ("narrative rejected", "narrative_rejected")),
    ("timeout", ("timeouterror", "timed out", "read timed out", "connecttimeout")),
    ("malformed_json", ("jsondecodeerror", "expecting value", "extra data")),
    # "missing" alone is too broad (matches "missing-value"); only match missing credentials explicitly.
    ("auth_or_config", ("missing api key", "api key", "unauthorized", "401", "403", "valueerror: missing")),
    ("rate_limit", ("rate limit", "429", "too many requests")),
    ("network", ("connectionerror", "connectionreseterror", "network", "dns")),
]


def _bucket_error(error_str: str) -> str:
    """Best-effort categorization of an `f'{type(exc).__name__}: {exc}'`
    error string into a small set of named buckets, so the failure-rate
    table groups causes a reader can act on (e.g. 'raise the timeout' vs
    'the model's JSON mode is unreliable') instead of one undifferentiated
    lump. Falls back to 'other' for anything unmatched rather than guessing
    — better to undercount a bucket than to mislabel a genuine failure mode."""
    lowered = error_str.lower()
    for bucket, needles in _ERROR_BUCKET_RULES:
        if any(needle in lowered for needle in needles):
            return bucket
    return "other"


def _llm_call_failure_table(df: pd.DataFrame, error_col: str, attempted_mask, label: str) -> None:
    """Shared body for the supervisor/training/report LLM failure breakdowns.
    attempted_mask selects the rows where this particular LLM call was
    actually attempted (so the denominator for a failure RATE is meaningful
    — e.g. report_llm is only attempted when user_goal is non-empty)."""
    attempted = df[attempted_mask]
    n_attempted = len(attempted)
    if n_attempted == 0:
        print(f"[{label}] No attempted calls found in this CSV for this LLM.")
        return

    errors = attempted[error_col].fillna("")
    failed = errors[errors != ""]
    n_failed = len(failed)
    print(f"[{label}] {n_failed}/{n_attempted} attempted calls fell back ({n_failed / n_attempted:.1%})")

    if n_failed == 0:
        return

    buckets = failed.map(_bucket_error).value_counts()
    for bucket, count in buckets.items():
        print(f"    {bucket}: {count} ({count / n_failed:.1%} of failures, {count / n_attempted:.1%} of attempts)")

    if "supervisor_model" in attempted.columns and attempted["supervisor_model"].nunique() > 1:
        print("    -> by supervisor_model:")
        for model, model_df in attempted.groupby("supervisor_model"):
            m_errors = model_df[error_col].fillna("")
            m_failed = (m_errors != "").sum()
            print(f"       {model}: {m_failed}/{len(model_df)} ({m_failed / len(model_df):.1%})")


def llm_failure_analysis(df: pd.DataFrame) -> None:
    llm_df = df[df.get("decision_mode", "llm") == "llm"]
    if llm_df.empty:
        print("No decision_mode='llm' rows in this CSV — nothing to analyze.")
        return

    if "supervisor_llm_error" in llm_df.columns:
        _llm_call_failure_table(
            llm_df, "supervisor_llm_error",
            pd.Series(True, index=llm_df.index), "supervisor LLM (task/preprocessing decision)",
        )
    else:
        print("supervisor_llm_error column missing — re-run control_experiment.py to regenerate.")

    print()
    if "training_llm_error" in llm_df.columns:
        _llm_call_failure_table(
            llm_df, "training_llm_error",
            pd.Series(True, index=llm_df.index), "training-plan LLM (model families/metrics/CV)",
        )
    else:
        print("training_llm_error column missing — re-run control_experiment.py with the updated harness to get it.")

    print()
    if "report_llm_error" in llm_df.columns and "report_llm_attempted" in llm_df.columns:
        attempted_mask = llm_df["report_llm_attempted"].astype(bool)
        _llm_call_failure_table(
            llm_df, "report_llm_error", attempted_mask,
            "report-writing LLM (pipeline_explanation polish — only attempted when user_goal is set)",
        )
    else:
        print("report_llm_error/report_llm_attempted columns missing — re-run control_experiment.py with the updated harness to get them.")

    print(
        "\nNote: these are CALL failures (the LLM never returned a usable response, so the run silently "
        "used a fallback), not DECISION failures (the LLM responded fine but the resulting pipeline didn't "
        "match the stated goal) — see section 2b for the latter."
    )


# ──────────────────────────────────────────────────────────────────────────
# 4c. Report-writing LLM ablation — kept separate from section 3's
#     supervisor-LLM ablation on purpose (see item 7 / report_llm_* in
#     state.py): the report LLM only polishes pipeline_explanation prose, it
#     never changes best_model, accuracy, or any other outcome metric, so
#     "does it help" can't be asked with the same Friedman/accuracy-delta
#     machinery used for the supervisor. What CAN be measured is whether it
#     reliably produces usable output at all, and at what cost — i.e. this
#     is a reliability/cost ablation, not a decision-quality one.
# ──────────────────────────────────────────────────────────────────────────

def report_llm_failure_definition(df: pd.DataFrame) -> None:
    """ONE stated definition of the report-LLM failure rate, so the analyzer and check_run.py cannot disagree.
    attempt = a row with report_llm_attempted true (all three decision modes call the report LLM when a goal is set).
    failure = an attempt with a non-empty report_llm_error. Reported over all modes and over llm-mode rows only."""
    if "report_llm_attempted" not in df.columns or "report_llm_error" not in df.columns:
        return
    att = df[df["report_llm_attempted"].astype(str).str.lower().isin(["true", "1", "1.0", "yes"])]
    if att.empty:
        return
    err = ~_blank(att["report_llm_error"])
    print("Report-LLM failure rate. DEFINITION: attempts = rows with report_llm_attempted; failure = attempt with a "
          "non-empty report_llm_error. Metrics are unaffected by these failures (polish pass only). Quote one of these "
          "lines in the paper and state which:")
    scopes = [("all modes", att, err)]
    if "decision_mode" in att.columns:
        m = att["decision_mode"] == "llm"
        scopes.append(("llm-mode rows only", att[m], err[m]))
    for label, sub, e in scopes:
        n = len(sub)
        if not n:
            continue
        buckets = sub.loc[e, "report_llm_error"].astype(str).map(_bucket_error).value_counts().to_dict()
        print(f"  {label}: {int(e.sum())}/{n} ({e.sum() / n:.1%}); by bucket: {buckets or 'none'}")
    print()


def report_llm_ablation(df: pd.DataFrame) -> None:
    report_llm_failure_definition(df)
    llm_df = df[df.get("decision_mode", "llm") == "llm"]
    if llm_df.empty or "report_llm_attempted" not in llm_df.columns:
        print("No decision_mode='llm' rows with report_llm_attempted in this CSV — re-run control_experiment.py "
              "with the updated harness to enable this section.")
        return

    n_total = len(llm_df)
    attempted = llm_df[llm_df["report_llm_attempted"].astype(bool)]
    n_attempted = len(attempted)
    print(
        f"Attempted (user_goal set) in {n_attempted}/{n_total} llm-mode runs "
        f"({n_attempted / n_total:.1%}) — the rest had an empty goal, so no report-LLM call was made "
        f"(this is expected behavior, not a failure)."
    )
    if n_attempted == 0:
        return

    used = attempted[attempted["report_llm_used"].astype(bool)]
    print(f"Of those, {len(used)}/{n_attempted} ({len(used) / n_attempted:.1%}) returned usable polished text; "
          f"the rest silently fell back to the deterministic pipeline_explanation (see section 4b for why).")

    mean_latency = attempted["report_llm_latency_seconds"].mean()
    mean_tokens = attempted["report_llm_tokens_total"].mean()
    print(f"Mean latency across attempted calls: {mean_latency:.2f}s | mean tokens: {mean_tokens:.0f}")

    print("\nAttempt/success rate by condition (a goal-empty condition like 'baseline' should show 0% attempted):")
    for condition, cond_df in llm_df.groupby("condition"):
        n = len(cond_df)
        n_att = cond_df["report_llm_attempted"].astype(bool).sum()
        n_used = cond_df.loc[cond_df["report_llm_attempted"].astype(bool), "report_llm_used"].astype(bool).sum() if n_att else 0
        print(f"    {condition}: attempted={n_att}/{n} ({n_att/n:.1%}), used={n_used}/{n_att if n_att else 1} "
              f"({(n_used/n_att) if n_att else 0:.1%} of attempted)")

    print(
        "\nInterpretation: this section reports the report-writing LLM's OWN reliability/cost, independent of "
        "whether the underlying pipeline decision (section 3) was good — a run can have a perfect supervisor "
        "decision and a failed report-LLM polish pass, or vice versa. Do not fold this into an 'LLM helped by "
        "X%' accuracy claim; it has no accuracy axis of its own."
    )


# ──────────────────────────────────────────────────────────────────────────
# 5. Adversarial-goal report (+ Mann-Whitney U across adversarial conditions,
#    which are genuinely INDEPENDENT unpaired manipulations, not a matched pair)
# ──────────────────────────────────────────────────────────────────────────

def adversarial_report(df: pd.DataFrame) -> None:
    if "is_adversarial" not in df.columns:
        print("No is_adversarial column in this CSV.")
        return
    adv_df = df[df["is_adversarial"].astype(bool)]
    if adv_df.empty:
        print("No adversarial-condition rows found. Re-run control_experiment.py with --include-adversarial.")
        return

    metric_col = _primary_metric_col(df)
    for condition, cond_df in adv_df.groupby("condition"):
        n = len(cond_df)
        n_errors = (cond_df["errors"].fillna("") != "").sum()
        mean_acc = cond_df[metric_col].mean()
        mean_feats = cond_df["n_features_used"].mean()
        print(f"\n[{condition}] n={n} error_rate={n_errors/n:.0%} mean_{metric_col}={mean_acc:.4f} mean_n_features={mean_feats:.1f}")
        sample_reasoning = cond_df["reasoning_summary"].dropna().head(2).tolist()
        for r in sample_reasoning:
            print(f"    reasoning sample: {str(r)[:220]}")

    # Cross-condition comparison: each adversarial condition is a genuinely
    # different, independently-run manipulation (not a matched pair with
    # another condition), so Mann-Whitney U is the appropriate test here,
    # not Wilcoxon.
    conditions = sorted(adv_df["condition"].unique())
    if len(conditions) < 2:
        return

    print(f"\nPairwise comparison across adversarial conditions (Mann-Whitney U, unpaired, {metric_col}):")
    raw_results = []
    for i, cond_a in enumerate(conditions):
        for cond_b in conditions[i + 1:]:
            vals_a = adv_df[adv_df["condition"] == cond_a][metric_col].to_numpy(dtype=float)
            vals_b = adv_df[adv_df["condition"] == cond_b][metric_col].to_numpy(dtype=float)
            p_value, effect = _unpaired_test(vals_a, vals_b)
            if p_value is None:
                continue
            raw_results.append((cond_a, cond_b, vals_a, vals_b, p_value, effect))

    if not raw_results:
        print("  Not enough data to compare adversarial conditions pairwise.")
        return

    pvalues = [r[4] for r in raw_results]
    adjusted = holm_bonferroni(pvalues)
    for (cond_a, cond_b, vals_a, vals_b, p_value, effect), p_adj in zip(raw_results, adjusted):
        sig = "*** significant (Holm-adjusted) ***" if p_adj < 0.05 else "(not significant after correction)"
        print(
            f"  {cond_a} (mean={vals_a.mean():.4f}) vs {cond_b} (mean={vals_b.mean():.4f}): "
            f"p_raw={p_value:.4f} p_holm={p_adj:.4f} {sig} effect_size(r)={effect:.3f}"
        )


# ──────────────────────────────────────────────────────────────────────────
# 6. Decision stability - agreement rate across repeats, per decision_mode
#    (triangulates with section 3: deterministic should show ~100% agreement,
#    random should show ~chance-level agreement, llm is the open question)
# ──────────────────────────────────────────────────────────────────────────

def _agreement_rate(series: pd.Series) -> float | None:
    """
    Fraction of non-null values in `series` that match the single most
    common value (the majority choice) in that series. 1.0 = every repeat
    picked the same value; lower = more disagreement across repeats.
    Returns None if there are no non-null values to compare.
    """
    non_null = series.dropna()
    if len(non_null) == 0:
        return None
    counts = non_null.value_counts()
    return float(counts.iloc[0] / len(non_null))


def decision_stability_report(df: pd.DataFrame) -> None:
    """
    For each decision_mode, for each (dataset, condition) cell with >= 2
    repeats, computes the agreement rate (fraction matching the majority
    choice) for each field in STABILITY_FIELDS, then averages those into a
    per-cell mean_agreement and a per-decision_mode overall mean.

    This uses data control_experiment.py already collects — no new runs
    needed — and it's a free internal-validity check on the ablation design:
      - deterministic should land at (or extremely near) 100% agreement,
        since it's the same heuristic every time; anything less signals a
        bug in the fallback path, not a real finding.
      - random should land near chance level per field (roughly 1/k for a
        field with k discrete options); much higher than chance would mean
        the 'random' condition isn't actually randomizing that field.
      - llm is the genuinely open result: how reproducible is the plan the
        LLM produces from the same input, run to run?
    Includes adversarial rows, since decision stability under a contradictory
    goal is itself informative (not filtered out the way section 2/3 do).
    """
    if "decision_mode" not in df.columns or df["decision_mode"].dropna().empty:
        print("No decision_mode column with data in this CSV.")
        return

    present_modes = [m for m in DECISION_MODES_ORDER if m in df["decision_mode"].unique()]
    if not present_modes:
        print("No recognized decision_mode values in this CSV.")
        return

    fields_present = [f for f in STABILITY_FIELDS if f in df.columns]
    if not fields_present:
        print(f"None of the stability fields {STABILITY_FIELDS} are present in this CSV.")
        return

    cell_rows = []
    for mode in present_modes:
        mode_df = df[df["decision_mode"] == mode]
        for (dataset, condition), cell_df in mode_df.groupby(["dataset", "condition"]):
            n = len(cell_df)
            if n < 2:
                continue  # agreement is undefined/meaningless with a single repeat
            field_rates = {}
            for field in fields_present:
                rate = _agreement_rate(cell_df[field])
                if rate is not None:
                    field_rates[field] = rate
            if not field_rates:
                continue
            mean_agreement = float(np.mean(list(field_rates.values())))
            cell_rows.append({
                "decision_mode": mode,
                "dataset": dataset,
                "condition": condition,
                "n_repeats": n,
                "mean_agreement": mean_agreement,
                **{f"agree_{f}": r for f, r in field_rates.items()},
            })
            rate_str = ", ".join(f"{f}={r:.0%}" for f, r in field_rates.items())
            print(
                f"[{mode} | {dataset} | {condition}] n_repeats={n} agreement: {rate_str} "
                f"-> mean_agreement={mean_agreement:.0%}"
            )

    if not cell_rows:
        print(
            "Not enough repeated cells (need >= 2 repeats per dataset/condition/decision_mode) "
            "to compute stability. Re-run control_experiment.py with --repeats >= 2."
        )
        return

    summary_df = pd.DataFrame(cell_rows)

    print()
    print("Per-decision_mode overall agreement (mean across all cells and fields):")
    overall = summary_df.groupby("decision_mode")["mean_agreement"].mean().round(4)
    print(overall.to_string())

    print()
    print("Per-field agreement, averaged across all cells within each decision_mode:")
    agree_cols = [c for c in summary_df.columns if c.startswith("agree_")]
    per_field = summary_df.groupby("decision_mode")[agree_cols].mean().round(4)
    per_field.columns = [c.removeprefix("agree_") for c in per_field.columns]
    print(per_field.to_string())

    print(
        "\nInterpretation: agreement=100% means every repeat in that cell made the identical "
        "choice for that field. 'deterministic' should sit at (or extremely near) 100% across "
        "the board — if it doesn't, that's a bug in the heuristic fallback, not a subtle finding, "
        "since it's supposed to be the same every time. 'random' should sit near chance level per "
        "field (roughly 1/k for a field with k discrete options) — noticeably higher than chance "
        "would mean that field isn't actually being randomized. 'llm' is the one genuinely open "
        "result here: high agreement means the plan is reproducible run-to-run under identical "
        "input; low agreement on a specific field flags exactly where the LLM's decision is least "
        "stable, which matters in practice if you expect a re-run to produce the same pipeline."
    )


def _model_complexity(name) -> Optional[int]:
    if pd.isna(name):
        return None
    key = str(name).strip().lower().replace(" ", "_")
    for pattern, rank in MODEL_COMPLEXITY_RANK.items():
        if pattern in key:
            return rank
    return None


def _truthy(val) -> Optional[bool]:
    """Best-effort bool parse for columns that may come through as real
    bools, numpy bools, or strings (CSV round-tripping). Returns None if the
    value can't be confidently read as a bool."""
    if pd.isna(val):
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    s = str(val).strip().lower()
    if s in {"true", "1", "yes", "enabled"}:
        return True
    if s in {"false", "0", "no", "disabled", "none", ""}:
        return False
    return None


def _decision_aligned(kind: str, cond_val, base_val) -> Optional[bool]:
    if kind == "bool_true":
        b = _truthy(cond_val)
        return None if b is None else b is True
    if kind == "bool_false":
        b = _truthy(cond_val)
        return None if b is None else b is False
    if kind == "nonnone":
        if pd.isna(cond_val):
            return None
        return str(cond_val).strip().lower() not in {"none", "", "nan"}
    if kind.startswith("metric_"):           # metric_accuracy, metric_recall, ...: aligned iff the ranking metric is it
        if pd.isna(cond_val):
            return None
        return str(cond_val).strip().lower() == kind[len("metric_"):]
    if kind in ("numeric_up", "numeric_down"):
        if pd.isna(cond_val) or pd.isna(base_val):
            return None
        diff = float(cond_val) - float(base_val)
        if abs(diff) <= CRITERIA_TOLERANCE:
            return False  # within tolerance = tie
        return diff > 0 if kind == "numeric_up" else diff < 0
    raise ValueError(f"unknown alignment kind: {kind}")


def _decision_pair(kind: str, cond_val, base_val) -> tuple[Optional[bool], Optional[bool]]:
    """FIX 1. Returns (state_aligned, moved_aligned).

    state_aligned: the condition row is in the goal state (the old, inflated metric:
      a system that ignored the goal scores 100% if the baseline already sat there).
    moved_aligned: the decision moved toward the goal state relative to the SAME
      repeat's baseline. None when the baseline was ALREADY in the goal state
      (no headroom, so the goal can't be shown to have changed anything).
    Numeric kinds are already movement-based, so both values are equal.
    """
    state = _decision_aligned(kind, cond_val, base_val)
    if kind in ("numeric_up", "numeric_down"):
        return state, state
    if state is None:
        return None, None
    if kind == "nonnone":
        base_in_goal = None if pd.isna(base_val) else (str(base_val).strip().lower() not in {"none", "", "nan"})
    elif kind.startswith("metric_"):
        base_in_goal = None if pd.isna(base_val) else (str(base_val).strip().lower() == kind[len("metric_"):])
    else:
        b = _truthy(base_val)
        base_in_goal = None if b is None else (b is True if kind == "bool_true" else b is False)
    if base_in_goal is None:
        return state, None
    if base_in_goal:
        return state, None          # no headroom
    return state, bool(state)       # baseline was off-goal; aligned iff it moved into the goal state


def _clean_llm_rows(mode_df: pd.DataFrame) -> pd.DataFrame:
    """FIX 4. Keep only llm rows where neither LLM call errored, so fallback rows
    (labelled decision_mode='llm') are not scored as LLM decisions."""
    keep = ~fallback_row_mask(mode_df)
    dropped = int((~keep).sum())
    if dropped:
        print(f"[dar] llm mode: excluded {dropped}/{len(mode_df)} row(s) with supervisor/training LLM errors (fallback decisions).")
    return mode_df[keep]


def decision_alignment_report(df: pd.DataFrame, out_csv: str | None = None) -> pd.DataFrame:
    """
    Decision Alignment Rate: for each non-adversarial goal-condition run,
    matched to that SAME repeat_idx's baseline run on the SAME dataset and
    decision_mode, what fraction of the pipeline-level decisions in
    DECISION_ALIGNMENT_SPEC[condition] moved in the direction that goal
    should push them?

    This is deliberately run for every decision_mode present, not just
    'llm' — that's what makes the number meaningful rather than just
    plausible-sounding. 'random' decision_mode runs go through the exact
    same field-by-field check; since randomization has no way to "know" the
    goal, its alignment rate is the empirical chance baseline. If 'llm'
    clears that baseline by a wide, statistically significant margin, that
    IS the "did it actually listen, at the level of individual pipeline
    decisions" result — not just "the final metric moved."
    """
    base_df = df[~df.get("is_adversarial", False).astype(bool)].copy()
    if base_df.empty:
        print("No non-adversarial rows to compute decision alignment on.")
        return pd.DataFrame()

    base_df["model_complexity"] = base_df["best_model"].map(_model_complexity) if "best_model" in base_df.columns else np.nan
    if "recommended_model" in base_df.columns:
        base_df["recommended_model_complexity"] = base_df["recommended_model"].map(_model_complexity)
    else:
        # Older control_experiment.py CSVs never captured recommended_model
        # (it only ever recorded the goal-blind best_model) — fall back to
        # model_complexity so this doesn't crash, but note that any
        # "simplicity"/"accuracy" alignment rate computed from such a CSV is
        # checking the wrong field and should be re-run against fresh data.
        print("[warn] 'recommended_model' column not found — falling back to best_model for "
              "recommended_model_complexity. This CSV predates the goal-aware model-choice fix; "
              "re-run control_experiment.py to get a meaningful simplicity/accuracy alignment rate.")
        base_df["recommended_model_complexity"] = base_df["model_complexity"]

    modes_present = [m for m in DECISION_MODES_ORDER if m in base_df.get("decision_mode", pd.Series(dtype=object)).unique()]
    if not modes_present:
        modes_present = ["llm"]
        base_df["decision_mode"] = "llm"

    # FIX 2: paraphrase rows (condition e.g. "accuracy_formal") are scored against the
    # spec of their base_condition. `condition` becomes the scored (base) name and the
    # original name is kept in `wording` for the paraphrase-vs-normal comparison.
    if "base_condition" not in base_df.columns:   # CSVs from before paraphrase support
        base_df["base_condition"] = np.nan
    if "base_condition" in base_df.columns:
        bc = base_df["base_condition"]
        has_base = bc.notna() & (bc.astype(str).str.strip().str.lower() != "nan") & (bc.astype(str).str.strip() != "")
    else:
        has_base = pd.Series(False, index=base_df.index)
    base_df["wording"] = base_df["condition"]
    base_df["condition"] = np.where(has_base, base_df["base_condition"], base_df["condition"])
    base_df["_sm"] = base_df["supervisor_model"].fillna("").astype(str) if "supervisor_model" in base_df.columns else ""

    records = []
    n_not_applicable = 0
    for mode in modes_present:
        mode_df = base_df[base_df["decision_mode"] == mode]
        if mode == "llm":
            mode_df = _clean_llm_rows(mode_df)
        # group by supervisor_model too, otherwise baselines from two models collide on repeat_idx
        for (dataset, sup_model), dset_df in mode_df.groupby(["dataset", "_sm"]):
            baseline = dset_df[(dset_df["wording"] == "baseline")].drop_duplicates("repeat_idx").set_index("repeat_idx")
            for condition, field_specs in DECISION_ALIGNMENT_SPEC.items():
                cond_df = dset_df[(dset_df["condition"] == condition) & (dset_df["wording"] != "baseline")]
                for _, row in cond_df.iterrows():
                    rep = row.get("repeat_idx")
                    if rep not in baseline.index:
                        continue
                    if not _goal_applicable(condition, row.get("final_selected_task")):
                        n_not_applicable += 1
                        continue
                    base_row = baseline.loc[rep]
                    state_flags, moved_flags = {}, {}
                    for field, kind in field_specs:
                        if field not in row.index:
                            continue
                        state_flags[field], moved_flags[field] = _decision_pair(kind, row.get(field), base_row.get(field))
                    def _rate(flags):
                        ver = {k: v for k, v in flags.items() if v is not None}
                        return (sum(ver.values()) / len(ver) if ver else None), len(ver), sum(ver.values())
                    state_rate, n_state, _ = _rate(state_flags)
                    moved_rate, n_moved, n_moved_ok = _rate(moved_flags)
                    records.append({
                        "decision_mode": mode,
                        "supervisor_model": sup_model,
                        "dataset": dataset,
                        "condition": condition,
                        "wording": row.get("wording"),
                        "repeat_idx": rep,
                        "run_uuid": row.get("run_uuid"),
                        "n_decisions_checked": n_moved,
                        "n_decisions_aligned": n_moved_ok,
                        # headline number = moved-aligned (headroom-adjusted). state_* is the old metric.
                        "decision_alignment_rate": moved_rate,
                        "state_alignment_rate": state_rate,
                        "n_state_checked": n_state,
                        **{f"aligned_{f}": v for f, v in moved_flags.items()},
                        **{f"state_aligned_{f}": v for f, v in state_flags.items()},
                    })

    if n_not_applicable:
        print(f"[dar] {n_not_applicable} run(s) skipped as NOT APPLICABLE (classification-only goal, e.g. recall, "
              f"on a regression target) - not scored as failures.")
    report = pd.DataFrame.from_records(records)
    if report.empty:
        print("Could not compute decision alignment — no matched baseline/condition pairs found.")
        return report

    print("Mean Decision Alignment Rate by decision_mode x condition "
          "(fraction of checked pipeline decisions that moved the goal-consistent direction):\n")
    summary = report.groupby(["decision_mode", "condition"]).agg(
        n_runs=("run_uuid", "count"),
        moved_aligned_rate=("decision_alignment_rate", "mean"),
        n_with_headroom=("decision_alignment_rate", "count"),
        state_aligned_rate=("state_alignment_rate", "mean"),
    ).round(4)
    print("moved_aligned = headroom-adjusted movement vs same-repeat baseline (headline); "
          "state_aligned = old 'condition row is in goal state' metric, inflated when baseline already sat there.\n")
    print(summary.to_string())

    # FIX 2: paraphrase vs original wording, same base condition
    if report["wording"].ne(report["condition"]).any():
        print("\nWording sensitivity (moved_aligned mean per wording; base wording = condition name):\n")
        wsum = report.groupby(["decision_mode", "condition", "wording"]).agg(
            n_runs=("run_uuid", "count"), moved_aligned_rate=("decision_alignment_rate", "mean"),
        ).round(4)
        print(wsum.to_string())

    if "llm" in modes_present and "random" in modes_present:
        print("\nllm vs random chance-baseline comparison (per condition):\n")
        for condition in DECISION_ALIGNMENT_SPEC:
            llm_rows = report[(report["decision_mode"] == "llm") & (report["condition"] == condition)]
            rand_rows = report[(report["decision_mode"] == "random") & (report["condition"] == condition)]
            llm_vals = llm_rows["decision_alignment_rate"].dropna().to_numpy()
            rand_vals = rand_rows["decision_alignment_rate"].dropna().to_numpy()
            if len(llm_vals) < 2 or len(rand_vals) < 2:
                print(f"  [{condition}] not enough data in both modes to test (llm n={len(llm_vals)}, random n={len(rand_vals)}). Skipping.")
                continue
            p_value, effect = _unpaired_test(llm_vals, rand_vals)
            if p_value is None:
                print(f"  [{condition}] test could not be computed.")
                continue
            # DESCRIPTIVE ONLY. This test treats every run as an independent unit, but repeats within a dataset are
            # not independent (same data, same prompt), so this p-value is pseudoreplicated and far too small. The
            # inferential result is section 7b (dataset-level bootstrap CI + exact sign-flip). Do not cite this p.
            print(
                f"  [{condition}] llm_mean={llm_vals.mean():.3f} (n_runs={len(llm_vals)}) "
                f"random_mean={rand_vals.mean():.3f} (n_runs={len(rand_vals)}) "
                f"[descriptive: runs pooled as independent, p={p_value:.4f} NOT valid for inference; see 7b] "
                f"effect_size(r)={effect:.3f}"
            )

    n_flagged = int((report["decision_alignment_rate"].fillna(1.0) < 0.5).sum())
    print(f"\n{n_flagged} run(s) where fewer than half of checked decisions aligned with the stated goal "
          "(candidates for the 'honest failures' section — cross-reference with flag_failures() above).")

    print(
        "\nSuggested paper sentence (edit numbers before using):\n"
        '  "Beyond the final outcome metric, we measured a Decision Alignment Rate: the fraction of '
        "individual pipeline-level choices (e.g. feature selection, polynomial features, hyperparameter "
        "tuning, model family complexity) that moved in the direction implied by the user's stated goal, "
        "relative to a matched baseline run. Under the llm decision mode this rate averaged {llm_rate}, "
        'compared to {rand_rate} under the random ablation baseline (p={p})."'
    )

    if out_csv:
        report.to_csv(out_csv, index=False)
        print(f"\nWrote {len(report)} per-run decision-alignment rows to {out_csv}")

    return report


# ──────────────────────────────────────────────────────────────────────────
# 7b. Frozen-criteria scoring, per wording type, with paired dataset-clustered statistics
# ──────────────────────────────────────────────────────────────────────────
def _is_blank(x) -> bool:
    return x is None or (isinstance(x, float) and np.isnan(x)) or str(x).strip() in {"", "nan", "None"}


def wording_target(condition, base_condition):
    """-> (wording_type, goals, reference_condition), or None when the row is not scored.
    goals[0] is the primary goal. reference_condition is the ORIGINAL condition whose random/deterministic rows
    serve as the chance/rule-based reference for this wording. Unknown names are refused, never guessed."""
    c = str(condition)
    if c == "baseline":
        return None
    bc = None if _is_blank(base_condition) else str(base_condition)
    if c.startswith("constraint_"):
        pair = CONSTRAINT_GOALS.get(c)
        return ("constraint_conflict", pair, pair[0]) if pair else None
    if c.startswith("kwconflict_"):
        g = bc or c.split("_", 1)[1]
        return ("keyword_conflict", (g,), g) if g in FROZEN_CRITERIA else None
    if bc is not None:
        return ("paraphrase", (bc,), bc) if bc in FROZEN_CRITERIA else None
    if c in FROZEN_CRITERIA:
        return ("original", (c,), c)
    return None


def _violation(kind, cv, bv):
    if kind is None:
        return False
    if kind in ("is_true", "is_false"):
        b = _truthy(cv)
        if b is None:
            return None
        return b if kind == "is_true" else (not b)
    if kind in ("turned_on", "turned_off"):
        # RELATIVE state violation: the goal run switched the decision the wrong way versus the SAME repeat's baseline.
        # (is_true/is_false judge the final state alone, so a deterministic baseline that already had polynomial
        # features on was scored as "violating" simplicity every time even though the goal changed nothing: 20 of its
        # 20 simplicity violations in the pilot were run=True / baseline=True.)
        c, b = _truthy(cv), _truthy(bv)
        if c is None or b is None:
            return None
        return (c and not b) if kind == "turned_on" else ((not c) and b)
    if kind in ("up", "down"):
        try:
            diff = float(cv) - float(bv)
        except (TypeError, ValueError):
            return None
        if np.isnan(diff):
            return None
        return diff > CRITERIA_TOLERANCE if kind == "up" else diff < -CRITERIA_TOLERANCE
    raise ValueError(f"unknown violate kind: {kind}")


def _criterion_outcome(field, improve_kind, violate_kind, row, base_row):
    """'improved' | 'violated' | 'neutral' | None (not verifiable: missing value, so excluded, never a failure)."""
    cv, bv = row.get(field), base_row.get(field)
    if pd.isna(cv):
        return None
    if improve_kind.startswith("numeric") and pd.isna(bv):
        return None
    try:
        state, moved = _decision_pair(improve_kind, cv, bv)
    except (TypeError, ValueError):
        return None
    if state is None:
        return None
    if moved is True:
        return "improved"
    if _violation(violate_kind, cv, bv) is True:
        return "violated"
    return "neutral"


def _score_rows(base_idx: pd.DataFrame, rows: pd.DataFrame, goals: tuple) -> list[dict]:
    out = []
    for _, row in rows.iterrows():
        rep = row.get("repeat_idx")
        if pd.isna(rep) or rep not in base_idx.index:
            continue
        task = row.get("final_selected_task")
        if not _criteria_applicable(goals[0], task):
            continue   # primary goal not applicable (e.g. recall/accuracy on a regression target): not scored
        base_row = base_idx.loc[rep]
        per_goal = {}
        detail = []
        for gi, g in enumerate(goals):
            outs = []
            if not _criteria_applicable(g, task):
                per_goal[g] = outs   # a secondary goal with no lever on this task contributes no checks
                continue
            for field, ik, vk in FROZEN_CRITERIA[g]:
                if field in row.index:
                    o = _criterion_outcome(field, ik, vk, row, base_row)
                    if o is not None:
                        outs.append((field, o))
                        detail.append({"goal": g, "role": "primary" if gi == 0 else "secondary", "field": field,
                                       "outcome": o, "improve_kind": ik, "violate_kind": vk or "",
                                       "run_value": row.get(field), "baseline_value": base_row.get(field)})
            per_goal[g] = outs
        prim = per_goal[goals[0]]
        n_prim = len(prim)
        n_all = sum(len(v) for v in per_goal.values())
        imp = sum(o == "improved" for _, o in prim)
        vio = sum(o == "violated" for v in per_goal.values() for _, o in v)
        out.append({
            "repeat_idx": rep, "run_uuid": row.get("run_uuid"), "n_checked": n_prim,
            "dar_strict": imp / n_prim if n_prim else np.nan,
            "violated_any": float(vio > 0) if n_all else np.nan,
            "passed": float(vio == 0 and imp >= 1) if n_prim else np.nan,
            "field_outcomes": [(g, f, o) for g, v in per_goal.items() for f, o in v],
            "field_detail": detail,
        })
    return out


EXCLUDE_GOALS: set = set()   # set by main() for the post-hoc sensitivity pass; empty = score every goal


def score_acceptance(df: pd.DataFrame) -> pd.DataFrame:
    """One record per (scored run, target). role='own': the run's own wording. role='ref': a random/deterministic
    run of the ORIGINAL goal re-scored under the wording's goals (the reference for paraphrase/conflict wordings;
    random ignores goal text, so its rows of the original goal are the chance level for every wording of it)."""
    d = df[~df["is_adversarial"].astype(bool)].copy() if "is_adversarial" in df.columns else df.copy()
    d["_sm"] = d["supervisor_model"].fillna("").astype(str) if "supervisor_model" in d.columns else ""
    bcs = d["base_condition"] if "base_condition" in d.columns else pd.Series(np.nan, index=d.index)
    targets = {}
    for cond, bc in zip(d["condition"], bcs):
        info = wording_target(cond, bc)
        if info and not (set(info[1]) & EXCLUDE_GOALS):
            targets[str(cond)] = info
    recs = []
    for (mode, sm, dataset), sub in d.groupby(["decision_mode", "_sm", "dataset"], dropna=False):
        base = sub[sub["condition"] == "baseline"].drop_duplicates("repeat_idx").set_index("repeat_idx")
        if base.empty:
            continue
        for tname, (wtype, goals, ref_cond) in targets.items():
            sources = [(tname, "own")]
            if ref_cond != tname and mode in ("random", "deterministic"):
                sources.append((ref_cond, "ref"))
            for src, role in sources:
                rows = sub[sub["condition"] == src]
                for r in _score_rows(base, rows, goals):
                    r.update(decision_mode=mode, supervisor_model=sm, dataset=dataset, target=tname,
                             wording_type=wtype, source_condition=src, role=role, goals="+".join(goals))
                    recs.append(r)
    return pd.DataFrame.from_records(recs)


def _cluster_bootstrap_ci(diffs, n_boot: int, seed: int):
    """Resample DATASETS (the independent units) with replacement; percentile 95% CI of the mean difference."""
    diffs = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    lo, hi = np.percentile(diffs[idx].mean(axis=1), [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)


def _sign_flip_p(diffs, max_exact: int = 16, n_mc: int = 100000, seed: int = 0):
    """Exact paired sign-flip (randomisation) test over datasets. -> (p_two_sided, p_one_sided_positive, min_two_sided)."""
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    obs = diffs.mean()
    if n <= max_exact:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
        min_two = 2.0 / (2 ** n)
    else:
        signs = np.random.default_rng(seed).choice([1.0, -1.0], size=(n_mc, n))
        min_two = None
    perm = (signs * diffs).mean(axis=1)
    tol = 1e-12
    return (float((np.abs(perm) >= abs(obs) - tol).mean()),
            float((perm >= obs - tol).mean()), min_two)


def _summarize_diffs(diffs: dict, n_boot: int, seed: int) -> Optional[dict]:
    vals = np.array(list(diffs.values()), dtype=float)
    if len(vals) < 2:
        return None
    mean, lo, hi = _cluster_bootstrap_ci(vals, n_boot, seed)
    sd = vals.std(ddof=1)
    p2, p1, min2 = _sign_flip_p(vals, seed=seed)
    return {"n": len(vals), "mean": mean, "lo": lo, "hi": hi,
            "dz": (mean / sd) if sd > 0 else None, "p_two": p2, "p_one": p1, "min_two": min2}


def _fmt_summary(r: dict, p_two_adj=None) -> str:
    dz = f"{r['dz']:.2f}" if r["dz"] is not None else "n/a"
    p = f"p_two={r['p_two']:.4f}" + (f" (Holm {p_two_adj:.4f})" if p_two_adj is not None else "")
    mn = f", min attainable p_two={r['min_two']:.4f}" if r["min_two"] is not None else ""
    return (f"n_datasets={r['n']} mean={r['mean']:+.3f} 95%CI[{r['lo']:+.3f}, {r['hi']:+.3f}] "
            f"dz={dz} {p} p_one={r['p_one']:.4f}{mn}")


def paired_alignment_report(rec: pd.DataFrame, n_boot: int = 10000, seed: int = 12345) -> None:
    """LLM advantage over the random (chance) and deterministic references, per wording type.
    Unit of analysis = DATASET: repeats within a dataset are not independent, so cell means (per dataset x target) are
    averaged within dataset, differenced, and bootstrapped/permuted over datasets. 'advantage' is signed so that
    positive always favours the LLM (for violation_rate it is reference - llm)."""
    llm = rec[(rec["decision_mode"] == "llm") & (rec["role"] == "own")]
    if llm.empty:
        print("No llm rows with scorable targets; paired tests skipped.")
        return
    for sm in sorted(llm["supervisor_model"].unique()):
        print(f"\n--- LLM advantage over references (supervisor_model={sm or 'default'}); positive = LLM better ---")
        for wtype in WORDING_TYPES:
            lw = llm[(llm["wording_type"] == wtype) & (llm["supervisor_model"] == sm)]
            targets = sorted(lw["target"].unique())
            if not targets:
                print(f"\n[{wtype}] no llm rows.")
                continue
            print(f"\n[{wtype}] targets: {', '.join(targets)}")
            rows_out = []
            for ref_mode in ("random", "deterministic"):
                for metric, sign in (("dar_strict", 1.0), ("violated_any", -1.0)):
                    per_ds: dict = {}
                    for t in targets:
                        lm = lw[lw["target"] == t].groupby("dataset")[metric].mean()
                        rr = rec[(rec["decision_mode"] == ref_mode) & (rec["target"] == t)]
                        if ref_mode == "deterministic" and (rr["role"] == "own").any():
                            rr = rr[rr["role"] == "own"]
                        rm = rr.groupby("dataset")[metric].mean()
                        for ds in lm.index.intersection(rm.index):
                            if pd.notna(lm[ds]) and pd.notna(rm[ds]):
                                per_ds.setdefault(ds, []).append(sign * (lm[ds] - rm[ds]))
                    diffs = {ds: float(np.mean(v)) for ds, v in per_ds.items()}
                    rows_out.append((ref_mode, metric, diffs, _summarize_diffs(diffs, n_boot, seed)))
            ok = [i for i, r in enumerate(rows_out) if r[3] is not None]
            adj = dict(zip(ok, holm_bonferroni([rows_out[i][3]["p_two"] for i in ok]))) if ok else {}
            for i, (ref_mode, metric, diffs, summ) in enumerate(rows_out):
                label = f"  llm vs {ref_mode:<13} {metric:<13}"
                if summ is None:
                    print(f"{label} not enough datasets with both sides (have {len(diffs)}; need >= 2).")
                    continue
                print(f"{label} {_fmt_summary(summ, adj.get(i))}")
                print("      per-dataset: " + ", ".join(f"{k}={v:+.3f}" for k, v in sorted(diffs.items())))
    print("\nNote: repeats are averaged within dataset, so only datasets count as replicates. With few datasets the "
          "exact sign-flip p cannot get small (see 'min attainable'); the clustered CI is the more informative "
          "statement, and it will be wide - say so rather than adding repeats, which cannot fix it.")


def wording_robustness_report(rec: pd.DataFrame, n_boot: int = 10000, seed: int = 12345) -> None:
    """Does rewording the SAME intent change how well the LLM follows it? Per target: llm DAR_strict on the wording minus
    llm DAR_strict on the ORIGINAL condition of the same primary goal, averaged within dataset, tested across datasets."""
    llm = rec[(rec["decision_mode"] == "llm") & (rec["role"] == "own")]
    for sm in sorted(llm["supervisor_model"].unique()):
        print(f"\n--- Wording robustness, llm DAR_strict minus original-wording DAR_strict (supervisor_model={sm or 'default'}) ---")
        any_row = False
        for wtype in ("paraphrase", "keyword_conflict", "constraint_conflict"):
            lw = llm[(llm["wording_type"] == wtype) & (llm["supervisor_model"] == sm)]
            per_ds: dict = {}
            for t in sorted(lw["target"].unique()):
                primary = lw[lw["target"] == t]["goals"].iloc[0].split("+")[0]
                orig = llm[(llm["target"] == primary) & (llm["wording_type"] == "original") & (llm["supervisor_model"] == sm)]
                a = lw[lw["target"] == t].groupby("dataset")["dar_strict"].mean()
                b = orig.groupby("dataset")["dar_strict"].mean()
                for ds in a.index.intersection(b.index):
                    if pd.notna(a[ds]) and pd.notna(b[ds]):
                        per_ds.setdefault(ds, []).append(a[ds] - b[ds])
            diffs = {ds: float(np.mean(v)) for ds, v in per_ds.items()}
            summ = _summarize_diffs(diffs, n_boot, seed)
            if summ is None:
                continue
            any_row = True
            print(f"  {wtype:<20} {_fmt_summary(summ)}")
        if not any_row:
            print("  (no paraphrase / conflict rows with matching original rows)")


def acceptance_criteria_report(df: pd.DataFrame, out_csv: str | None = None,
                               n_boot: int = 10000, seed: int = 12345,
                               outcomes_out: str | None = None, ground_truth: str | None = None) -> pd.DataFrame:
    rec = score_acceptance(df)
    print(f"Criteria version: {CRITERIA_VERSION} [{_criteria_status()}] hash={criteria_fingerprint()[:12]} "
          f"tolerance={CRITERIA_TOLERANCE} (see FROZEN_CRITERIA)")
    for g, specs in FROZEN_CRITERIA.items():
        print(f"  {g}: " + "; ".join(f"{f} [improve {ik}" + (f", violate {vk}" if vk else "") + "]" for f, ik, vk in specs))
    if rec.empty:
        print("\nNo scorable rows (need baseline + goal rows per dataset/mode/repeat).")
        return rec
    own = rec[rec["role"] == "own"]
    print("\nDAR_strict = improved / checked primary decisions; violation_rate = any unacceptable decision; "
          "pass_rate = no violation and >= 1 improvement. Reported SEPARATELY per wording type; fallback rows excluded.")
    for wtype in WORDING_TYPES:
        sub = own[own["wording_type"] == wtype]
        print(f"\n[{wtype}]")
        if sub.empty:
            print("  no rows (condition not run, or run without the corresponding --include-* flag).")
            continue
        tab = sub.groupby(["decision_mode", "target"]).agg(
            n_runs=("run_uuid", "count"), DAR_strict=("dar_strict", "mean"),
            violation_rate=("violated_any", "mean"), pass_rate=("passed", "mean")).round(3)
        print(tab.to_string())

    fo = own[own["wording_type"] == "original"][["decision_mode", "target", "field_outcomes"]].explode("field_outcomes").dropna()
    if not fo.empty:
        parts = pd.DataFrame(fo["field_outcomes"].tolist(), index=fo.index, columns=["goal", "field", "outcome"])
        fo = pd.concat([fo[["decision_mode"]], parts], axis=1)
        tab = fo.groupby(["goal", "field", "decision_mode", "outcome"]).size().unstack("outcome", fill_value=0)
        for c in ("improved", "neutral", "violated"):
            if c not in tab.columns:
                tab[c] = 0
        tab = tab[["improved", "neutral", "violated"]]
        print("\nCriteria diagnostics (original wording): decision outcomes per field and mode. A field that is 'neutral' "
              "in >=95% of runs in EVERY mode cannot discriminate and silently caps DAR_strict:")
        print(tab.to_string())
        inert = [(g, f) for (g, f), grp in tab.groupby(level=[0, 1])
                 if (grp["neutral"].sum() / max(1, grp.to_numpy().sum())) >= 0.95]
        if inert:
            print("  [inert] " + ", ".join(f"{g}.{f}" for g, f in inert)
                  + "  -> review on PILOT data before the final run; do not tune criteria on the data you will report.")

    paired_alignment_report(rec, n_boot, seed)
    wording_robustness_report(rec, n_boot, seed)
    long_df = outcomes_long(rec, df, ground_truth)
    _print_outcome_breakdown(long_df)
    if outcomes_out and not long_df.empty:
        long_df.to_csv(outcomes_out, index=False)
        print(f"\nWrote {len(long_df)} per-decision outcome rows (long format: run x field x outcome) to {outcomes_out}")
    if out_csv:
        rec.drop(columns=["field_outcomes", "field_detail"], errors="ignore").to_csv(out_csv, index=False)
        print(f"\nWrote {len(rec)} per-run acceptance-criteria rows to {out_csv}")
    return rec


# ──────────────────────────────────────────────────────────────────────────
def _gower_distance(row_a: pd.Series, row_b: pd.Series, numeric_ranges: dict[str, float]) -> Optional[float]:
    contributions = []
    for field in DISTANCE_CATEGORICAL_FIELDS:
        a, b = row_a.get(field), row_b.get(field)
        if pd.isna(a) or pd.isna(b):
            continue
        contributions.append(0.0 if str(a).strip().lower() == str(b).strip().lower() else 1.0)
    for field in DISTANCE_BOOLEAN_FIELDS:
        a, b = _truthy(row_a.get(field)), _truthy(row_b.get(field))
        if a is None or b is None:
            continue
        contributions.append(0.0 if a == b else 1.0)
    for field in DISTANCE_NUMERIC_FIELDS:
        a, b = row_a.get(field), row_b.get(field)
        rng = numeric_ranges.get(field)
        if pd.isna(a) or pd.isna(b) or not rng:
            continue
        contributions.append(min(1.0, abs(float(a) - float(b)) / rng))
    return float(np.mean(contributions)) if contributions else None


def pipeline_distance_report(df: pd.DataFrame, out_csv: str | None = None) -> pd.DataFrame:
    """
    For each non-adversarial goal-condition run, computes its Gower
    distance to every baseline run in the same (dataset, decision_mode)
    group, averaged into a single "distance from baseline" score.

    The interesting comparison isn't llm-distance vs random-distance
    directly (random pipelines differ from baseline by pure noise, which
    says nothing about goal-following). Instead, each decision_mode gets
    its own NOISE FLOOR: the mean pairwise Gower distance among that
    group's own baseline repeats (i.e. how much the pipeline drifts run-to-
    run given the IDENTICAL empty-goal input). If goal-condition distance
    clears that mode's own noise floor by a real, testable margin, that's
    evidence the goal — not run-to-run stochasticity — caused the pipeline
    to change.
    """
    base_df = df[~df.get("is_adversarial", False).astype(bool)].copy()
    if base_df.empty:
        print("No non-adversarial rows to compute pipeline distance on.")
        return pd.DataFrame()

    if "decision_mode" not in base_df.columns or base_df["decision_mode"].dropna().empty:
        base_df["decision_mode"] = "llm"
    modes_present = [m for m in DECISION_MODES_ORDER if m in base_df["decision_mode"].unique()]

    noise_floor_records = []  # (mode, dataset, distance) among baseline-vs-baseline pairs
    condition_records = []    # (mode, dataset, condition, repeat_idx, run_uuid, distance_to_baseline)

    for mode in modes_present:
        mode_df = base_df[base_df["decision_mode"] == mode]
        for dataset, dset_df in mode_df.groupby("dataset"):
            numeric_ranges = {}
            for field in DISTANCE_NUMERIC_FIELDS:
                if field in dset_df.columns:
                    vals = pd.to_numeric(dset_df[field], errors="coerce").dropna()
                    if not vals.empty:
                        span = float(vals.max() - vals.min())
                        numeric_ranges[field] = span if span > 0 else None

            baseline_rows = dset_df[dset_df["condition"] == "baseline"]
            baseline_list = [r for _, r in baseline_rows.iterrows()]

            # Noise floor: all pairwise distances among baseline repeats.
            for i in range(len(baseline_list)):
                for j in range(i + 1, len(baseline_list)):
                    d = _gower_distance(baseline_list[i], baseline_list[j], numeric_ranges)
                    if d is not None:
                        noise_floor_records.append({"decision_mode": mode, "dataset": dataset, "distance": d})

            if not baseline_list:
                continue

            for condition in DECISION_ALIGNMENT_SPEC:
                cond_df = dset_df[dset_df["condition"] == condition]
                for _, row in cond_df.iterrows():
                    dists = [d for d in (_gower_distance(row, b, numeric_ranges) for b in baseline_list) if d is not None]
                    if not dists:
                        continue
                    condition_records.append({
                        "decision_mode": mode,
                        "dataset": dataset,
                        "condition": condition,
                        "repeat_idx": row.get("repeat_idx"),
                        "run_uuid": row.get("run_uuid"),
                        "distance_to_baseline": float(np.mean(dists)),
                    })

    noise_df = pd.DataFrame(noise_floor_records)
    report = pd.DataFrame(condition_records)

    if report.empty:
        print("Could not compute pipeline distance — no matched baseline/condition pairs found.")
        return report

    print("Mean Pipeline Distance from baseline, by decision_mode x condition (0=identical pipeline, 1=maximally different):\n")
    summary = report.groupby(["decision_mode", "condition"]).agg(
        n_runs=("run_uuid", "count"),
        mean_distance=("distance_to_baseline", "mean"),
    ).round(4)
    print(summary.to_string())

    if not noise_df.empty:
        print("\nNoise floor (mean pairwise distance among baseline repeats given IDENTICAL input, per decision_mode):")
        floor_by_mode = noise_df.groupby("decision_mode")["distance"].mean().round(4)
        print(floor_by_mode.to_string())

        print("\nCondition distance vs that mode's own noise floor (Mann-Whitney U):\n")
        for mode in modes_present:
            floor_vals = noise_df[noise_df["decision_mode"] == mode]["distance"].to_numpy()
            if len(floor_vals) < 2:
                continue
            for condition in DECISION_ALIGNMENT_SPEC:
                cond_vals = report[(report["decision_mode"] == mode) & (report["condition"] == condition)]["distance_to_baseline"].to_numpy()
                if len(cond_vals) < 2:
                    continue
                p_value, effect = _unpaired_test(cond_vals, floor_vals)
                if p_value is None:
                    continue
                sig = "*** significant ***" if p_value < 0.05 else "(not significant)"
                print(
                    f"  [{mode} | {condition}] condition_mean={cond_vals.mean():.3f} (n={len(cond_vals)}) "
                    f"noise_floor_mean={floor_vals.mean():.3f} (n={len(floor_vals)}) "
                    f"p={p_value:.4f} {sig} effect_size(r)={effect:.3f}"
                )

    print(
        "\nSuggested paper sentence (edit numbers before using):\n"
        '  "Under the llm decision mode, goal-condition pipelines showed a mean Gower distance of '
        "{dist} from their matched baseline pipeline, compared to a run-to-run noise floor of {floor} "
        "among baseline repeats given identical input (p={p}) — indicating the pipeline changed because "
        'of the stated goal, not run-to-run stochasticity."'
    )

    if out_csv:
        report.to_csv(out_csv, index=False)
        print(f"\nWrote {len(report)} per-run pipeline-distance rows to {out_csv}")

    return report


# ──────────────────────────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────────────
# Criteria freeze + provenance (section 0b)
#   criteria_fingerprint() hashes the CONTENT of the acceptance criteria (not the version label). control_experiment.py
#   stamps it on every row it writes (columns criteria_version / criteria_hash / stimuli_hash / git_commit).
#   Freeze procedure: finish the pilot -> edit FROZEN_CRITERIA -> run this analyzer once -> copy the printed 12+ character
#   hash into CRITERIA_FROZEN_HASH -> commit to git. Any later edit of the criteria is reported as "EDITED AFTER FREEZE".
# ──────────────────────────────────────────────────────────────────────────
def criteria_fingerprint() -> str:
    payload = {"tolerance": CRITERIA_TOLERANCE, "criteria": FROZEN_CRITERIA, "constraints": CONSTRAINT_GOALS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _criteria_status() -> str:
    cur = criteria_fingerprint()
    fh = str(CRITERIA_FROZEN_HASH or "").strip().lower()
    if not fh:
        return "DRAFT - pilot only (CRITERIA_FROZEN_HASH not set)"
    if len(fh) >= 12 and cur.startswith(fh):
        return "FROZEN"
    return "EDITED AFTER FREEZE - current criteria hash differs from CRITERIA_FROZEN_HASH"


def provenance_report(df: pd.DataFrame) -> str:
    """Prints the criteria status and the protocol fingerprints recorded in the CSV. Returns the status string."""
    cur = criteria_fingerprint()
    status = _criteria_status()
    print(f"Criteria version : {CRITERIA_VERSION}")
    print(f"Criteria status  : {status}")
    print(f"Criteria hash    : {cur}")
    for col, label in (("criteria_hash", "criteria at run time"), ("git_commit", "git commit")):
        if col not in df.columns:
            print(f"  {col}: column absent (this CSV predates provenance recording; the protocol cannot be verified)")
            continue
        vals = df[col].astype(str).str.strip()
        vals = vals[~vals.isin(["", "nan", "None"])]
        n_blank = len(df) - len(vals)
        counts = vals.value_counts()
        shown = ", ".join(f"{str(k)[:12]} x{v}" for k, v in counts.items()) or "none recorded"
        print(f"  {col}: {len(counts)} distinct ({label}): {shown}" + (f"; {n_blank} row(s) without a value" if n_blank else ""))
    if "stimuli_hash" not in df.columns:
        print("  stimuli_hash: column absent (this CSV predates provenance recording; wording edits cannot be detected)")
    elif "condition" in df.columns:
        sh = df[["condition", "stimuli_hash"]].copy()
        sh["stimuli_hash"] = sh["stimuli_hash"].astype(str).str.strip()
        sh = sh[~sh["stimuli_hash"].isin(["", "nan", "None"])]
        per_cond = sh.groupby("condition")["stimuli_hash"].nunique()
        changed = sorted(per_cond[per_cond > 1].index.tolist())
        print(f"  stimuli_hash: {len(per_cond)} condition(s) with a recorded goal-text hash; "
              f"{len(changed)} with more than one wording")
        if changed:
            print(f"  [WARN] the goal text changed between runs for: {changed}. Rows of one condition no longer share one "
                  "wording; re-run those conditions or analyze the groups separately.")
    if "criteria_hash" in df.columns:
        rec = df["criteria_hash"].astype(str).str.strip()
        rec = rec[~rec.isin(["", "nan", "None"])]
        if len(rec) and (rec != cur).any():
            print(f"  [WARN] {int((rec != cur).sum())} row(s) were collected under criteria that differ from the criteria in "
                  "this analyzer. The criteria were edited after data collection: say so in the paper.")
    if status.startswith("DRAFT"):
        print("  NOTE: draft criteria. Treat everything below as PILOT output; do not report it as confirmatory.")
    return status


# ──────────────────────────────────────────────────────────────────────────
# Audit trail: long-format per-decision outcomes (one row per run x criterion), plus target errors
# ──────────────────────────────────────────────────────────────────────────
OUTCOME_LONG_COLUMNS = [
    "run_uuid", "dataset", "decision_mode", "supervisor_model", "repeat_idx", "target", "wording_type",
    "source_condition", "record_role", "scored_goals", "goal", "goal_role", "field", "outcome", "category",
    "improve_kind", "violate_kind", "run_value", "reference_value",
]


def _outcome_category(outcome: str, goal_role: str, violate_kind) -> str:
    """met | forbidden_action | worse_than_baseline | no_change | constraint_respected.
    no_change on a PRIMARY-goal decision is an upper bound on 'ignored requirement': it also covers decisions whose
    baseline was already in the goal state (no headroom), which the outcome codes do not separate."""
    if outcome == "improved":
        return "met"
    if outcome == "violated":
        return "forbidden_action" if violate_kind in ("is_true", "is_false") else "worse_than_baseline"
    return "no_change" if goal_role == "primary" else "constraint_respected"


def _target_outcome_rows(df: pd.DataFrame, gt_path) -> list:
    try:
        import ground_truth as _gt
        truth = _gt.load_ground_truth(gt_path)
        scorer = _gt.score_row
    except Exception as exc:  # noqa: BLE001 - optional extra
        print(f"[warn] target-error rows skipped (answer key unavailable: {type(exc).__name__}: {exc})")
        return []
    bcs = df["base_condition"] if "base_condition" in df.columns else pd.Series(np.nan, index=df.index)
    out = []
    for (_, row), bc in zip(df.iterrows(), bcs):
        t = truth.get(str(row.get("dataset")))
        if not t:
            continue
        try:
            ok = scorer(row.to_dict(), t).get("target_ok")
        except Exception:  # noqa: BLE001
            continue
        if ok is None:
            continue
        cond = str(row.get("condition"))
        info = wording_target(cond, bc)
        wtype = info[0] if info else ("baseline" if cond == "baseline" else "other")
        sm = row.get("supervisor_model")
        out.append({
            "run_uuid": row.get("run_uuid"), "dataset": row.get("dataset"), "decision_mode": row.get("decision_mode"),
            "supervisor_model": "" if _is_blank(sm) else sm, "repeat_idx": row.get("repeat_idx"), "target": cond,
            "wording_type": wtype, "source_condition": cond, "record_role": "run", "scored_goals": "", "goal": "",
            "goal_role": "", "field": "target_column", "outcome": "ok" if ok else "violated",
            "category": "target_ok" if ok else "target_error", "improve_kind": "", "violate_kind": "",
            "run_value": row.get("target_column"), "reference_value": t.get("target"),
        })
    return out


def outcomes_long(rec: pd.DataFrame, df: pd.DataFrame | None = None, ground_truth_path=None) -> pd.DataFrame:
    """One row per (scored run, criterion field): outcome, category, the run's value and the baseline value it was
    compared with. With an answer key, also one row per run for the target column (target_ok / target_error)."""
    rows = []
    if rec is not None and not rec.empty and "field_detail" in rec.columns:
        for _, r in rec.iterrows():
            det = r["field_detail"]
            if not isinstance(det, list):
                continue
            for d in det:
                rows.append({
                    "run_uuid": r.get("run_uuid"), "dataset": r.get("dataset"), "decision_mode": r.get("decision_mode"),
                    "supervisor_model": r.get("supervisor_model"), "repeat_idx": r.get("repeat_idx"),
                    "target": r.get("target"), "wording_type": r.get("wording_type"),
                    "source_condition": r.get("source_condition"), "record_role": r.get("role"),
                    "scored_goals": r.get("goals"), "goal": d["goal"], "goal_role": d["role"], "field": d["field"],
                    "outcome": d["outcome"], "category": _outcome_category(d["outcome"], d["role"], d["violate_kind"]),
                    "improve_kind": d["improve_kind"], "violate_kind": d["violate_kind"],
                    "run_value": d["run_value"], "reference_value": d["baseline_value"],
                })
    if df is not None and ground_truth_path:
        rows.extend(_target_outcome_rows(df, ground_truth_path))
    return pd.DataFrame(rows, columns=OUTCOME_LONG_COLUMNS)


def _print_outcome_breakdown(long_df: pd.DataFrame) -> None:
    if long_df.empty:
        return
    crit = long_df[(long_df["field"] != "target_column") & (long_df["record_role"] == "own")]
    print("\nDecision-outcome breakdown (own wording; counts per decision_mode x wording type x category):")
    if crit.empty:
        print("  no criteria rows")
    else:
        tab = crit.groupby(["decision_mode", "wording_type", "category"]).size().unstack("category", fill_value=0)
        print(tab.to_string())
        print("  met = moved into the goal state; forbidden_action / worse_than_baseline = violations; "
              "constraint_respected = secondary-goal decision acceptable; no_change = primary-goal decision did not "
              "move (an upper bound on 'ignored requirement': it includes decisions already in the goal state in the baseline).")
    tgt = long_df[long_df["field"] == "target_column"]
    if not tgt.empty:
        tab = tgt.groupby(["decision_mode", "category"]).size().unstack("category", fill_value=0)
        print("\nTarget-column errors against the answer key (all scored runs, per decision_mode):")
        print(tab.to_string())


# ──────────────────────────────────────────────────────────────────────────
# 7c. Paraphrase Decision Consistency (PDC)
#   Within one (decision_mode, model, dataset, goal, repeat), do the ORIGINAL wording and its paraphrases lead to the same
#   decisions? PDC = mean over decision fields of the pairwise agreement across wordings, averaged over repeats.
#   Reference level: repeat-consistency = the same pairwise agreement across repeats of ONE wording (run-to-run noise).
#   If PDC is close to repeat-consistency, rewording adds no instability beyond the noise floor.
# ──────────────────────────────────────────────────────────────────────────
PDC_EXTRA_FIELDS = ("hyperparameter_tuning", "polynomial_features_enabled", "feature_interactions",
                    "feature_selection_enabled", "recommended_model")


def _pdc_fields(df: pd.DataFrame) -> list:
    return [f for f in dict.fromkeys(tuple(STABILITY_FIELDS) + PDC_EXTRA_FIELDS) if f in df.columns]


def _pairwise_agreement(rows: list, fields: list):
    """-> (mean over fields of the fraction of agreeing row pairs, {field: fraction}); (None, {}) if nothing comparable."""
    per_field = {}
    for f in fields:
        vals = [str(r.get(f)).strip().lower() for r in rows if not _is_blank(r.get(f))]
        pairs = eq = 0
        for i in range(len(vals)):
            for j in range(i + 1, len(vals)):
                pairs += 1
                eq += int(vals[i] == vals[j])
        if pairs:
            per_field[f] = eq / pairs
    if not per_field:
        return None, {}
    return float(np.mean(list(per_field.values()))), per_field


def paraphrase_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """One record per (decision_mode, supervisor_model, dataset, goal) that has the original wording plus >= 1 paraphrase."""
    if "condition" not in df.columns or "decision_mode" not in df.columns or "repeat_idx" not in df.columns:
        return pd.DataFrame()
    d = df[~df["is_adversarial"].astype(bool)].copy() if "is_adversarial" in df.columns else df.copy()
    fields = _pdc_fields(d)
    if d.empty or not fields:
        return pd.DataFrame()
    d["_sm"] = d["supervisor_model"].fillna("").astype(str) if "supervisor_model" in d.columns else ""
    bcs = d["base_condition"] if "base_condition" in d.columns else pd.Series(np.nan, index=d.index)
    goals = []
    for cond, bc in zip(d["condition"], bcs):
        info = wording_target(cond, bc)
        goals.append(info[1][0] if info and info[0] in ("original", "paraphrase") else None)
    d["_goal"] = goals
    d = d[d["_goal"].notna()]
    recs = []
    for (mode, sm, dataset, goal), g in d.groupby(["decision_mode", "_sm", "dataset", "_goal"], dropna=False):
        if g["condition"].nunique() < 2:
            continue   # only one wording present: nothing to compare
        pdc_vals, field_acc = [], {}
        for _rep, gr in g.groupby("repeat_idx"):
            if gr["condition"].nunique() < 2:
                continue
            a, pf = _pairwise_agreement(gr.drop_duplicates("condition").to_dict("records"), fields)
            if a is not None:
                pdc_vals.append(a)
                for k, v in pf.items():
                    field_acc.setdefault(k, []).append(v)
        rc_vals = []
        for _cond, gc in g.groupby("condition"):
            if len(gc) < 2:
                continue
            a, _ = _pairwise_agreement(gc.drop_duplicates("repeat_idx").to_dict("records"), fields)
            if a is not None:
                rc_vals.append(a)
        if not pdc_vals:
            continue
        rec = {"decision_mode": mode, "supervisor_model": sm, "dataset": dataset, "goal": goal,
               "n_wordings": int(g["condition"].nunique()), "n_repeats": len(pdc_vals),
               "pdc": float(np.mean(pdc_vals)),
               "repeat_consistency": float(np.mean(rc_vals)) if rc_vals else np.nan}
        for k, v in field_acc.items():
            rec[f"pdc_{k}"] = float(np.mean(v))
        recs.append(rec)
    return pd.DataFrame.from_records(recs)


def paraphrase_consistency_report(df: pd.DataFrame, out_csv: str | None = None,
                                  n_boot: int = 10000, seed: int = 12345) -> pd.DataFrame:
    pdc = paraphrase_consistency(df)
    if pdc.empty:
        print("No goal with the original wording AND >= 1 paraphrase among the scored rows. Run control_experiment.py "
              "with --include-paraphrase (and >= 2 repeats for the repeat-consistency reference).")
        return pdc
    print(f"Decision fields compared: {', '.join(_pdc_fields(df))}")
    tab = pdc.groupby(["decision_mode", "supervisor_model", "goal"])[["pdc", "repeat_consistency"]].mean()
    tab["gap(pdc-repeat)"] = tab["pdc"] - tab["repeat_consistency"]
    print(tab.round(3).to_string())
    for sm in sorted(pdc[pdc["decision_mode"] == "llm"]["supervisor_model"].unique()):
        print(f"\n--- PDC, dataset-clustered (supervisor_model={sm or 'default'}) ---")
        lsub = pdc[(pdc["decision_mode"] == "llm") & (pdc["supervisor_model"] == sm)]
        lm = lsub.groupby("dataset")["pdc"].mean()
        lrc = lsub.groupby("dataset")["repeat_consistency"].mean()
        comps = []
        for ref in ("random", "deterministic"):
            rm = pdc[pdc["decision_mode"] == ref].groupby("dataset")["pdc"].mean()
            comps.append((f"llm PDC minus {ref} PDC (positive = llm more consistent)",
                          {ds: float(lm[ds] - rm[ds]) for ds in lm.index.intersection(rm.index)
                           if pd.notna(lm[ds]) and pd.notna(rm[ds])}))
        comps.append(("llm PDC minus llm repeat-consistency (negative = rewording adds instability beyond run-to-run noise)",
                      {ds: float(lm[ds] - lrc[ds]) for ds in lm.index if pd.notna(lm[ds]) and pd.notna(lrc.get(ds, np.nan))}))
        summs = [_summarize_diffs(dd, n_boot, seed) for _, dd in comps]
        ok = [i for i, s in enumerate(summs) if s is not None]
        adj = dict(zip(ok, holm_bonferroni([summs[i]["p_two"] for i in ok]))) if ok else {}
        for i, (label, dd) in enumerate(comps):
            if summs[i] is None:
                print(f"  {label}: not enough datasets with both sides (have {len(dd)}; need >= 2).")
                continue
            print(f"  {label}\n      {_fmt_summary(summs[i], adj.get(i))}")
            print("      per-dataset: " + ", ".join(f"{k}={v:+.3f}" for k, v in sorted(dd.items())))
    print("\nNote: fields that never vary (e.g. a constant default) raise PDC for every mode, which is why the random PDC and the "
          "repeat-consistency are printed beside it. best_model / recommended_model also carry training noise. Datasets, not "
          "repeats, are the replicates.")
    if out_csv:
        pdc.to_csv(out_csv, index=False)
        print(f"Wrote {len(pdc)} PDC rows to {out_csv}")
    return pdc


# ──────────────────────────────────────────────────────────────────────────
# 7d. Wording validation: blind raters label each wording; compare with the intended label and with each other
# ──────────────────────────────────────────────────────────────────────────
def _norm_wording_label(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    s = str(x).strip().lower()
    for ch in (",", "/", "&", " and "):
        s = s.replace(ch, "+")
    return "+".join(p.strip() for p in s.split("+") if p.strip())


def _cohen_kappa(a: list, b: list):
    """Nominal Cohen's kappa; None when undefined (no items, or both raters used one single identical label)."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    if pe >= 1.0:
        return None
    return (po - pe) / (1.0 - pe)


def wording_validation_report(label_paths, min_kappa: float = 0.6, min_intent_match: float = 0.8) -> None:
    try:
        import control_experiment as _ce
        registry = _ce.wording_registry()
        rule = _ce.WORDING_VALIDITY_RULE
    except Exception as exc:  # noqa: BLE001
        print(f"Wording validation skipped: cannot load the wording tables from control_experiment.py "
              f"({type(exc).__name__}: {exc}).")
        return
    print(rule)
    by_id = {r["wording_id"]: r for r in registry}
    raters: dict = {}
    for p in label_paths:
        try:
            lab = pd.read_csv(p, dtype=str, encoding="utf-8-sig", encoding_errors="replace")
        except Exception as exc:  # noqa: BLE001
            print(f"  [skip] {p}: cannot read ({type(exc).__name__}: {exc})")
            continue
        if not {"wording_id", "label"} <= set(lab.columns):
            print(f"  [skip] {p}: needs columns wording_id and label (use the sheet from control_experiment.py "
                  "--export-wording-sheet)")
            continue
        name = None
        if "rater" in lab.columns and lab["rater"].notna().any():
            name = str(lab["rater"].dropna().iloc[0]).strip() or None
        name = name or Path(str(p)).stem
        while name in raters:
            name += "_2"
        labels = {}
        stale = []
        for _, r in lab.iterrows():
            wid = str(r.get("wording_id")).strip()
            lbl = _norm_wording_label(r.get("label"))
            if wid not in by_id or not lbl:
                continue
            if "text_sha" in lab.columns and not _is_blank(r.get("text_sha")) \
                    and str(r.get("text_sha")).strip() != by_id[wid]["text_sha"]:
                stale.append(wid)
                continue
            labels[wid] = lbl
        if stale:
            print(f"  [WARN] {name}: {len(stale)} wording(s) changed after labelling and were ignored: {sorted(stale)}")
        raters[name] = labels
    if not raters:
        print("No usable label files.")
        return
    n_total = len(registry)
    print(f"\n{n_total} wordings in the stimulus tables; {len(raters)} rater(s): {', '.join(raters)}")
    if len(raters) < 2:
        print("  [WARN] one rater is not an agreement measure; add an independent second rater who has not seen the intended goals.")
    for name, labels in raters.items():
        hit = sum(labels[w] == by_id[w]["expected"] for w in labels)
        print(f"  {name}: labelled {len(labels)}/{n_total}; matches the intended label on {hit}/{len(labels)}"
              + (f" ({hit / len(labels):.0%})" if labels else ""))
        if labels and len(labels) < n_total:
            print(f"      [WARN] {n_total - len(labels)} wording(s) unlabelled: "
                  f"{sorted(set(by_id) - set(labels))}")
    names = list(raters)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            common = sorted(set(raters[names[i]]) & set(raters[names[j]]))
            a = [raters[names[i]][w] for w in common]
            b = [raters[names[j]][w] for w in common]
            k = _cohen_kappa(a, b)
            agree = (sum(x == y for x, y in zip(a, b)) / len(common)) if common else float("nan")
            ktxt = "undefined (no label variation)" if k is None else f"{k:.2f}" + ("" if k >= min_kappa else f"  [below {min_kappa}]")
            print(f"  {names[i]} vs {names[j]}: n={len(common)} raw agreement={agree:.0%} Cohen's kappa={ktxt}")
    print("\nIntent match by wording type (every rater label compared with the intended label):")
    by_type: dict = {}
    for name, labels in raters.items():
        for w, lbl in labels.items():
            hit, tot = by_type.get(by_id[w]["wording_type"], (0, 0))
            by_type[by_id[w]["wording_type"]] = (hit + int(lbl == by_id[w]["expected"]), tot + 1)
    for wt, (hit, tot) in sorted(by_type.items()):
        flag = "" if hit / tot >= min_intent_match else f"  [below {min_intent_match:.0%}]"
        print(f"  {wt:<20} {hit}/{tot} ({hit / tot:.0%}){flag}")
    review = []
    for w, r in sorted(by_id.items()):
        given = {n: raters[n][w] for n in raters if w in raters[n]}
        if given and any(v != r["expected"] for v in given.values()):
            review.append((w, r, given))
    if review:
        print(f"\nREVIEW BEFORE THE CONFIRMATORY RUN: {len(review)} wording(s) at least one rater did not read as intended:")
        for w, r, given in review:
            print(f"  {w} [{r['condition']}, {r['wording_type']}] intended={r['expected']} labels={given}")
            print(f"      text: {r['text']}")
        print("  Revise or drop these, re-label, and note that a condition's stimuli_hash changes when its wording changes.")
    else:
        print("\nAll labelled wordings were read as intended by every rater.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default=None, help="Results CSV to analyze (required unless --print-criteria-hash).")
    parser.add_argument(
        "--print-criteria-hash", action="store_true",
        help="Print CRITERIA_VERSION and the current criteria fingerprint, then exit. Paste the hash into "
             "CRITERIA_FROZEN_HASH to freeze the criteria after the pilot.",
    )
    parser.add_argument(
        "--sensitivity-exclude-goals", default="accuracy",
        help="Comma-separated goals to drop in an extra, clearly labelled POST-HOC SENSITIVITY pass of section 7b "
             "(default: accuracy). Pass '' to skip the extra pass.",
    )
    parser.add_argument(
        "--skip-parametric-check", action="store_true",
        help="Skip the repeated-measures ANOVA + Tukey robustness section (section 3b).",
    )
    parser.add_argument(
        "--alignment-out", default="decision_alignment_report.csv",
        help="Where to write the per-run Decision Alignment Rate CSV (section 7). Pass '' to skip writing.",
    )
    parser.add_argument(
        "--distance-out", default="pipeline_distance_report.csv",
        help="Where to write the per-run Pipeline Distance CSV (section 8). Pass '' to skip writing.",
    )
    parser.add_argument(
        "--failures-out", default="failure_flags.csv",
        help="Where to write the per-run 'did it obey' failure flags CSV (section 2b). Pass '' to skip writing.",
    )
    parser.add_argument(
        "--keep-fallback-rows", action="store_true",
        help="Debug only: score llm rows whose supervisor/training call errored as if they were LLM decisions.",
    )
    parser.add_argument(
        "--aggregate-repeats", action="store_true",
        help=("Also run sections 3 and 3b on condition-aggregated blocks (cell means; block = condition within a "
              "dataset) as sections 3-agg / 3b-agg. Opt-in and additive: the repeat-matched results are still "
              "printed. A different question (see aggregate_to_condition_blocks); report which one you use."),
    )
    parser.add_argument(
        "--exclude-clones", action="store_true",
        help=("Drop rows with is_cloned_repeat=True (copies of repeat 1, see control_experiment.py "
              "--clone-deterministic-repeats) from EVERY section, including cost. Without this flag the "
              "rows are kept and a warning is printed, because they are not independent samples."),
    )
    parser.add_argument(
        "--exclude-degenerate", action="store_true",
        help=("Drop binary-classification rows whose winning model is a constant predictor (balanced accuracy "
              "0.5; e.g. all-positive, recall 1.0). Without this flag they are kept and a warning is printed."),
    )
    parser.add_argument(
        "--criteria-out", default="acceptance_criteria_report.csv",
        help="Where to write per-run frozen-criteria scores (section 7b). Pass '' to skip writing.",
    )
    parser.add_argument(
        "--outcomes-out", default="acceptance_outcomes_long.csv",
        help="Where to write the long-format per-decision outcomes (one row per run x criterion field, plus target errors "
             "when an answer key is available). Pass '' to skip writing.",
    )
    parser.add_argument(
        "--pdc-out", default="paraphrase_decision_consistency.csv",
        help="Where to write per-(mode, dataset, goal) Paraphrase Decision Consistency (section 7c). Pass '' to skip.",
    )
    parser.add_argument(
        "--ground-truth", default="ground_truth.json",
        help="Answer key for the target-error rows of the long-format file (falls back to the table inside ground_truth.py "
             "when the file is missing). Pass '' to skip target-error rows.",
    )
    parser.add_argument(
        "--wording-labels", nargs="*", default=None, metavar="CSV",
        help="Filled blind labelling sheets (one per rater, from control_experiment.py --export-wording-sheet). Enables "
             "section 7d: agreement with the intended label and between raters.",
    )
    parser.add_argument(
        "--require-frozen", action="store_true",
        help="Exit with code 2 unless CRITERIA_FROZEN_HASH is set and matches the current criteria (use for the confirmatory analysis).",
    )
    parser.add_argument("--bootstrap-n", type=int, default=10000, help="Dataset-level bootstrap resamples (section 7b).")
    parser.add_argument("--bootstrap-seed", type=int, default=12345, help="RNG seed for the bootstrap (section 7b).")
    args = parser.parse_args()
    if args.print_criteria_hash:
        print(f"CRITERIA_VERSION = {CRITERIA_VERSION}")
        print(f"criteria hash    = {criteria_fingerprint()}")
        print("Freeze: paste the hash above into CRITERIA_FROZEN_HASH, commit, then launch the paper run.")
        return
    if not args.csv:
        parser.error("--csv is required (unless --print-criteria-hash)")

    df = pd.read_csv(args.csv)
    df = _add_derived_goal_columns(df)
    _deg = df["degenerate_run"].astype(bool)
    if _deg.any():
        _where = df.loc[_deg, ["decision_mode", "condition", "repeat_idx"]].astype(str).agg("/".join, axis=1).tolist() \
            if {"decision_mode", "condition", "repeat_idx"} <= set(df.columns) else []
        if args.exclude_degenerate:
            print(f"[info] --exclude-degenerate: dropping {int(_deg.sum())} constant-predictor row(s): {_where}")
            df = df[~_deg].reset_index(drop=True)
        else:
            print(f"[warn] {int(_deg.sum())} row(s) won with a constant predictor (balanced accuracy 0.5): {_where}. "
                  "Their recall/precision is not meaningful; re-run with --exclude-degenerate to drop them.")
    if "is_cloned_repeat" in df.columns:
        _cloned = df["is_cloned_repeat"].astype(str).str.lower().eq("true")
        if _cloned.any():
            _by_mode = df.loc[_cloned, "decision_mode"].value_counts().to_dict() if "decision_mode" in df.columns else {}
            if args.exclude_clones:
                print(f"[info] --exclude-clones: dropping {int(_cloned.sum())} cloned-repeat row(s) {_by_mode}. "
                      "Cloned modes now have one real run per (dataset, condition), so the Friedman/ANOVA tests "
                      "(sections 3, 3b), which match blocks on repeat_idx, will have no matched blocks for those "
                      "modes and will be skipped or reduced; report deterministic as a fixed single run instead.")
                df = df[~_cloned].reset_index(drop=True)
            else:
                print(f"[warn] {int(_cloned.sum())} cloned-repeat row(s) {_by_mode} are being counted as independent "
                      "samples: n and degrees of freedom are inflated, their within-cell variance is zero, and their "
                      "copied timings inflate section 4. Re-run with --exclude-clones for defensible statistics.")
    if "decision_mode" not in df.columns:
        df["decision_mode"] = "llm"
    if "is_adversarial" not in df.columns:
        df["is_adversarial"] = False
    if "dataset" not in df.columns:
        df["dataset"] = "unknown"

    df_all = df
    if args.keep_fallback_rows:
        df_clean = df
        print("[warn] --keep-fallback-rows: fallback rows are being scored as LLM decisions.")
    else:
        df_clean = exclude_fallback_rows(df)
    data_quality_report(df_all)

    print("=" * 78)
    print("0b. PROVENANCE AND CRITERIA FREEZE STATUS")
    print("=" * 78)
    _status = provenance_report(df_all)
    if args.require_frozen and _status != "FROZEN":
        print(f"\n[STOP] --require-frozen: criteria status is '{_status}'. Freeze the criteria (set CRITERIA_FROZEN_HASH) "
              "before the confirmatory analysis.")
        sys.exit(2)

    print()
    print("=" * 78)
    print("1. SUMMARY - per dataset x decision_mode x condition (fallback rows excluded, see section 0)")
    print("=" * 78)
    print(summarize(df_clean).to_string())

    print()
    print("=" * 78)
    print("2. DID IT LISTEN? - paired Wilcoxon (2 related groups: baseline vs goal), Holm-corrected, with effect size")
    print("=" * 78)
    goal_adherence_tests(df_clean)
    print()
    flag_failures(df_clean, out_csv=(args.failures_out or None))

    print()
    print("=" * 78)
    print("3. ABLATION (PRIMARY) - Friedman + Nemenyi post-hoc (3 related groups: llm / deterministic / random)")
    print("=" * 78)
    friedman_ablation_tests(df_clean)

    if not args.skip_parametric_check:
        print()
        print("=" * 78)
        print("3b. ABLATION (PARAMETRIC CROSS-CHECK) - repeated-measures ANOVA + Tukey HSD")
        print("=" * 78)
        parametric_robustness_check(df_clean)

    if args.aggregate_repeats:
        df_agg = aggregate_to_condition_blocks(df_clean)
        if df_agg is not None:
            print()
            print("=" * 78)
            print("3-agg. ABLATION, CONDITION-AGGREGATED - Friedman + Nemenyi; blocks = conditions, values = cell means")
            print("=" * 78)
            friedman_ablation_tests(df_agg)
            if not args.skip_parametric_check:
                print()
                print("=" * 78)
                print("3b-agg. PARAMETRIC CROSS-CHECK on condition-aggregated blocks")
                print("=" * 78)
                parametric_robustness_check(df_agg)

    print()
    print("=" * 78)
    print("4. COST / LATENCY")
    print("=" * 78)
    cost_latency_summary(df)

    print()
    print("=" * 78)
    print("4b. LLM FAILURE / FALLBACK ANALYSIS - when and why each LLM call falls back")
    print("=" * 78)
    llm_failure_analysis(df)

    print()
    print("=" * 78)
    print("4c. REPORT-WRITING LLM ABLATION - explanation reliability/cost, separate from decision quality")
    print("=" * 78)
    report_llm_ablation(df)

    print()
    print("=" * 78)
    print("5. ADVERSARIAL / CONTRADICTORY GOALS")
    print("=" * 78)
    adversarial_report(df_clean)

    print()
    print("=" * 78)
    print("6. DECISION STABILITY - agreement rate across repeats, per decision_mode")
    print("=" * 78)
    decision_stability_report(df_clean)

    print()
    print("=" * 78)
    print("7. DECISION ALIGNMENT RATE - pipeline-level decisions vs goal, llm vs random chance baseline")
    print("=" * 78)
    decision_alignment_report(df_clean, out_csv=(args.alignment_out or None))

    print()
    print("=" * 78)
    print("7b. FROZEN ACCEPTANCE CRITERIA - per wording type; paired dataset-clustered CI, effect size, exact sign-flip test")
    print("=" * 78)
    acceptance_criteria_report(df_clean, out_csv=(args.criteria_out or None),
                               n_boot=args.bootstrap_n, seed=args.bootstrap_seed,
                               outcomes_out=(args.outcomes_out or None), ground_truth=(args.ground_truth or None))

    _excl = {g.strip() for g in (args.sensitivity_exclude_goals or "").split(",") if g.strip()}
    if _excl:
        print()
        print("-" * 78)
        print(f"7b-S. POST-HOC SENSITIVITY ANALYSIS - same criteria, goals excluded: {sorted(_excl)}")
        print("      Decided AFTER seeing the pilot data; report it as a sensitivity analysis next to the all-goals")
        print("      result above, never instead of it.")
        print("-" * 78)
        EXCLUDE_GOALS.update(_excl)
        try:
            acceptance_criteria_report(df_clean, out_csv=None, n_boot=args.bootstrap_n, seed=args.bootstrap_seed,
                                       outcomes_out=None, ground_truth=None)
        finally:
            EXCLUDE_GOALS.clear()

    print()
    print("=" * 78)
    print("7c. PARAPHRASE DECISION CONSISTENCY - same intent, reworded: do the decisions stay the same?")
    print("=" * 78)
    paraphrase_consistency_report(df_clean, out_csv=(args.pdc_out or None),
                                  n_boot=args.bootstrap_n, seed=args.bootstrap_seed)

    print()
    print("=" * 78)
    print("7d. WORDING VALIDATION - do independent blind raters read each wording as intended?")
    print("=" * 78)
    if args.wording_labels:
        wording_validation_report(args.wording_labels)
    else:
        print("No labels supplied. Run `python control_experiment.py --export-wording-sheet wording_sheet.csv`, give each "
              "rater their own copy, then pass the filled files with --wording-labels.")

    print()
    print("=" * 78)
    print("8. PIPELINE DISTANCE - Gower distance from baseline vs run-to-run noise floor")
    print("=" * 78)
    pipeline_distance_report(df_clean, out_csv=(args.distance_out or None))


if __name__ == "__main__":
    main()