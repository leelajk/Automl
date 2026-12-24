from __future__ import annotations

import concurrent.futures
import json
import re
import time
from typing import Any, Dict, List, Optional
MODEL_CATALOG: Dict[str, List[tuple]] = {
    "binary_classification": [
        ("logistic_regression", "Logistic Regression", "linear_models"),
        ("decision_tree", "Decision Tree", "tree_models"),
        ("random_forest", "Random Forest", "tree_models"),
        ("gradient_boosting", "Gradient Boosting", "tree_models"),
        ("adaboost", "AdaBoost", "tree_models"),
        ("xgboost", "XGBoost", "tree_models"),
        ("lightgbm", "LightGBM", "tree_models"),
        ("catboost", "CatBoost", "tree_models"),
        ("svc_rbf", "SVM (RBF kernel)", "kernel_models"),
        ("knn", "K-Nearest Neighbors", "kernel_models"),
        ("mlp", "Neural Network (MLP)", "neural_models"),
    ],
    "regression": [
        ("linear_regression", "Linear Regression", "linear_models"),
        ("ridge", "Ridge Regression", "linear_models"),
        ("lasso", "Lasso Regression", "linear_models"),
        ("elasticnet", "ElasticNet", "linear_models"),
        ("decision_tree_regressor", "Decision Tree", "tree_models"),
        ("random_forest_regressor", "Random Forest", "tree_models"),
        ("gradient_boosting_regressor", "Gradient Boosting", "tree_models"),
        ("adaboost_regressor", "AdaBoost", "tree_models"),
        ("xgboost_regressor", "XGBoost", "tree_models"),
        ("lightgbm_regressor", "LightGBM", "tree_models"),
        ("catboost_regressor", "CatBoost", "tree_models"),
        ("svr", "SVM (SVR)", "kernel_models"),
        ("knn_regressor", "K-Nearest Neighbors", "kernel_models"),
        ("mlp_regressor", "Neural Network (MLP)", "neural_models"),
    ],
}
# multiclass classification uses the same catalog as binary
MODEL_CATALOG["multiclass_classification"] = MODEL_CATALOG["binary_classification"]


def _profile_stats(profile: Dict[str, Any], target_column: Optional[str]) -> Dict[str, Any]:
    row_count = int(profile.get("row_count", 0) or 0)
    column_summaries = profile.get("column_summaries", {}) or {}
    numeric_columns = [c for c in profile.get("numeric_columns", []) if c != target_column]
    categorical_columns = [
        c for c, s in column_summaries.items()
        if s.get("semantic_type") in {"categorical", "bool"} and c != target_column
    ]
    max_cardinality = max(
        (int(s.get("unique_count", 0) or 0) for c, s in column_summaries.items()
         if c in categorical_columns),
        default=0,
    )
    outliers = profile.get("outliers", {}) or {}
    total_outliers = sum(int(v or 0) for v in outliers.values())
    outlier_heavy = total_outliers > max(5, int(0.02 * max(row_count, 1)))
    missing_heavy = any(
        float(s.get("missing_pct", 0) or 0) > 0.15 for s in column_summaries.values()
    )
    has_missing = any(
        float(s.get("missing_pct", 0) or 0) > 0 for s in column_summaries.values()
    )
    return {
        "row_count": row_count,
        "numeric_count": len(numeric_columns),
        "categorical_count": len(categorical_columns),
        "max_cardinality": max_cardinality,
        "outlier_heavy": outlier_heavy,
        "missing_heavy": missing_heavy,
        "has_missing": has_missing,
        "high_dim": int(profile.get("estimated_high_dimensional_features", 0) or 0),
    }


def _feature_mix_phrase(stats: Dict[str, Any]) -> str:
    """A short, dataset-grounded description of the feature mix, for use in
    reason strings so they're anchored to this dataset's actual columns
    rather than reading as generic boilerplate about tabular data."""
    if stats["categorical_count"] == 0:
        mix = f"{stats['numeric_count']} numeric feature(s), no categorical columns"
    else:
        mix = f"{stats['numeric_count']} numeric / {stats['categorical_count']} categorical feature(s)"
    missing = "no missing values" if not stats["has_missing"] else "some missing values"
    return f"{mix}, {missing}"


def _score_model(model_key: str, family: str, task: str, stats: Dict[str, Any]) -> tuple:
    """Returns (recommended: bool, confidence: float 0-1, reason: str)."""
    row_count = stats["row_count"]
    small_data = 0 < row_count < 500
    large_data = row_count >= 20000
    many_categoricals = stats["categorical_count"] >= stats["numeric_count"]
    high_cardinality = stats["max_cardinality"] > 20
    wide_feature_space = stats["high_dim"] > 60

    if model_key in {"logistic_regression", "linear_regression", "ridge", "lasso", "elasticnet"}:
        if small_data:
            return True, 0.82, f"Only {row_count} rows — a linear model is far less likely to overfit than a large ensemble here."
        if stats["outlier_heavy"] and model_key in {"lasso", "elasticnet"}:
            return True, 0.6, "Regularized linear model, robust to the outliers detected in this dataset."
        return True, 0.55, "Fast, interpretable baseline — useful even if a non-linear model ends up winning."

    if model_key in {"decision_tree", "decision_tree_regressor"}:
        return True, 0.5, f"Simple, interpretable tree — a useful sanity check against the ensembles below, given {_feature_mix_phrase(stats)} in this dataset."

    if model_key in {"random_forest", "random_forest_regressor"}:
        if many_categoricals or stats["outlier_heavy"]:
            return True, 0.85, "Handles mixed categorical/numeric features and is naturally robust to the outliers in this dataset."
        return True, 0.75, f"Strong general-purpose default given {row_count} rows and {_feature_mix_phrase(stats)}."

    if model_key in {"gradient_boosting", "gradient_boosting_regressor"}:
        if large_data:
            return False, 0.3, f"Plain Gradient Boosting tends to be slower than XGBoost/LightGBM at {row_count} rows with little accuracy gain."
        return True, 0.55, f"With {_feature_mix_phrase(stats)}, sequential boosting often edges out a single Random Forest on data like this."

    if model_key in {"adaboost", "adaboost_regressor"}:
        if stats["outlier_heavy"]:
            return False, 0.3, "AdaBoost re-weights misclassified points each round, so it's unusually sensitive to the outliers detected in this dataset."
        if small_data:
            return True, 0.6, f"Only {row_count} rows — AdaBoost's simple weak learners are less prone to overfitting here than a deeper ensemble."
        return True, 0.45, f"A lighter-weight boosting alternative to Gradient Boosting/XGBoost, worth comparing given {_feature_mix_phrase(stats)}."

    if model_key in {"xgboost", "xgboost_regressor"}:
        if row_count >= 500:
            return True, 0.88, f"Dataset size ({row_count} rows) and {_feature_mix_phrase(stats)} suit gradient-boosted trees; XGBoost usually gives the strongest tabular accuracy."
        return True, 0.5, "Still worth trying, though gradient boosting typically needs more rows to show its advantage over simpler models."

    if model_key in {"lightgbm", "lightgbm_regressor"}:
        if large_data or wide_feature_space:
            return True, 0.85, f"LightGBM's histogram-based splits scale well to {row_count} rows / {stats['high_dim']} engineered features."
        return True, 0.55, f"Comparable to XGBoost, usually faster to train given {row_count} rows and {_feature_mix_phrase(stats)}."

    if model_key in {"catboost", "catboost_regressor"}:
        if high_cardinality:
            return True, 0.87, f"High-cardinality categorical column(s) detected (up to {stats['max_cardinality']} unique values) — CatBoost's native categorical handling avoids one-hot blow-up."
        if many_categoricals:
            return True, 0.6, "Handles categorical features natively without manual encoding."
        return False, 0.35, f"No strong categorical signal here ({_feature_mix_phrase(stats)}) — CatBoost's main advantage over XGBoost/LightGBM won't show up much."

    if model_key in {"svc_rbf", "svr"}:
        if large_data:
            return False, 0.2, f"SVM training scales poorly past a few thousand rows; at {row_count} rows this will be noticeably slower for little benefit."
        return True, 0.5, f"Effective on small-to-mid datasets with {_feature_mix_phrase(stats)}, especially with non-linear boundaries."

    if model_key in {"knn", "knn_regressor"}:
        if large_data or wide_feature_space:
            return False, 0.25, "KNN degrades in high-dimensional or large datasets (distance metrics become less meaningful, prediction gets slow)."
        return True, 0.45, f"Simple non-parametric baseline; works reasonably given {row_count} rows and {_feature_mix_phrase(stats)}."

    if model_key in {"mlp", "mlp_regressor"}:
        if small_data:
            return False, 0.25, f"Neural nets need more data than the {row_count} rows available here to outperform simpler models."
        return True, 0.5, f"Can capture complex non-linear interactions given {_feature_mix_phrase(stats)}, though usually needs tuning to beat gradient boosting."

    return True, 0.4, f"Included as a general candidate for this task, given {_feature_mix_phrase(stats)}."


def score_models_for_dataset(
    *,
    task: str,
    profile: Dict[str, Any],
    target_column: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Deterministic, always-available per-model recommendations."""
    catalog = MODEL_CATALOG.get(task, [])
    stats = _profile_stats(profile, target_column)
    results = []
    for model_key, display_name, family in catalog:
        recommended, confidence, reason = _score_model(model_key, family, task, stats)
        results.append({
            "model": model_key,
            "display_name": display_name,
            "family": family,
            "recommended": recommended,
            "confidence": round(confidence, 2),
            "reason": reason,
        })
    results.sort(key=lambda r: (-r["recommended"], -r["confidence"]))
    return results


def _json_only(text: str) -> str:
    import re
    text = text.strip()
    match = re.search(r"\[.*\]", text, re.DOTALL)
    return match.group(0) if match else text


def polish_recommendations_with_llm(
    *,
    task: str,
    heuristic_results: List[Dict[str, Any]],
    profile: Dict[str, Any],
    user_goal: str = "",
    target_column: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Best-effort: ask the training LLM (Groq) to rewrite the deterministic
    reasons in sharper, dataset-specific language. Never changes the
    recommended/confidence values decided heuristically — only the prose —
    so a bad LLM response can't silently change which models get trained.
    On ANY failure, returns heuristic_results unchanged.
    """
    try:
        from graph.supervisor import build_training_llm

        llm = build_training_llm()
        compact = [
            {"model": r["model"], "display_name": r["display_name"],
             "recommended": r["recommended"], "reason": r["reason"]}
            for r in heuristic_results
        ]
        # IMPORTANT: use target-excluded counts, not the raw profile counts.
        # profile["numeric_column_count"]/["categorical_column_count"] are
        # computed over the WHOLE dataframe (profile_dataframe() runs before
        # the target column is split out), so they include the target itself
        # when it's numeric/categorical. Feeding those raw counts to the LLM
        # is what previously produced reasons like "Fast baseline for 12
        # numeric features" on an 11-feature dataset — the LLM faithfully
        # repeated a count that silently included the target column.
        stats = _profile_stats(profile, target_column)
        prompt = f"""You are an ML data scientist explaining model choices to a user.
Task: {task}
User goal: {user_goal or "not specified"}
Dataset profile (row_count, FEATURE counts — target column already excluded): {json.dumps(profile.get("row_count"))} rows, \
{stats["numeric_count"]} numeric feature(s), {stats["categorical_count"]} categorical feature(s).
Do not include the target/label column when you state a feature count — the counts above already exclude it.

Here is a draft list of models with heuristic reasons:
{json.dumps(compact, indent=2)}

Rewrite each "reason" as ONE concise sentence (max 22 words), specific to this dataset.
Do NOT change any "model" or "recommended" values. Return ONLY a JSON array of
objects with keys "model" and "reason", same order, no markdown, no prose outside the array."""

        response = llm.invoke(prompt)
        content = getattr(response, "content", response)
        parsed = json.loads(_json_only(str(content)))
        if not isinstance(parsed, list):
            return heuristic_results

        reason_map = {
            str(item.get("model")): str(item.get("reason", "")).strip()
            for item in parsed if isinstance(item, dict) and item.get("reason")
        }
        polished = []
        for r in heuristic_results:
            new_r = dict(r)
            if r["model"] in reason_map:
                new_r["reason"] = reason_map[r["model"]]
                new_r["reason_source"] = "llm"
            else:
                new_r["reason_source"] = "heuristic"
            polished.append(new_r)
        return polished
    except Exception:
        return [dict(r, reason_source="heuristic") for r in heuristic_results]


def recommend_models(
    *,
    task: str,
    profile: Dict[str, Any],
    target_column: Optional[str] = None,
    user_goal: str = "",
    use_llm: bool = True,
) -> List[Dict[str, Any]]:
    """Main entry point: heuristic scoring, optionally polished by an LLM."""
    heuristic_results = score_models_for_dataset(task=task, profile=profile, target_column=target_column)
    if not heuristic_results:
        return []
    if not use_llm:
        return [dict(r, reason_source="heuristic") for r in heuristic_results]
    return polish_recommendations_with_llm(
        task=task, heuristic_results=heuristic_results, profile=profile, user_goal=user_goal,
        target_column=target_column,
    )


_METRIC_EXPLANATIONS: Dict[str, str] = {
    "accuracy": "the percentage of predictions that were exactly correct",
    "precision": "of the cases predicted positive, how many actually were",
    "recall": "of the actual positive cases, how many were correctly caught",
    "f1": "the balance between precision and recall",
    "f1_macro": "precision/recall balance averaged equally across classes, regardless of how common each class is — preferred over accuracy when class sizes are uneven",
    "f1_micro": "precision/recall balance computed globally across every prediction",
    "roc_auc": "how well the model separates classes across every possible decision threshold",
    "mae": "the average size of the prediction error, in the target's original units",
    "mse": "the average squared prediction error, which penalizes large misses more than small ones",
    "rmse": "the typical size of the prediction error, in the target's original units",
    "r2": "the proportion of variance in the target the model explains (1.0 = perfect)",
    "silhouette_score": "how well-separated the discovered clusters are",
}


def _explain_metric(metric_name: str) -> str:
    return _METRIC_EXPLANATIONS.get(str(metric_name or "").lower(), "")


# Rough interpretability ordering (lower = simpler/more interpretable), used
# only to find "the most interpretable model actually trained this run" when
# the user's stated goal was about simplicity/interpretability — never used
# to pick the winner, only to explain the trade-off against it.
_INTERPRETABILITY_RANK: Dict[str, int] = {
    "linear_regression": 0, "logistic_regression": 0, "ridge": 0, "lasso": 0, "elasticnet": 0,
    "decision_tree": 1, "decision_tree_regressor": 1,
    "knn": 2, "knn_regressor": 2,
    "random_forest": 3, "random_forest_regressor": 3, "adaboost": 3, "adaboost_regressor": 3,
    "svc_rbf": 4, "svr": 4,
    "gradient_boosting": 5, "gradient_boosting_regressor": 5,
    "xgboost": 5, "xgboost_regressor": 5, "lightgbm": 5, "lightgbm_regressor": 5,
    "catboost": 5, "catboost_regressor": 5,
    "mlp": 6, "mlp_regressor": 6,
}

_SIMPLICITY_GOAL_KEYWORDS = ("simpl", "interpret", "explain", "transparent")  # legacy; use goal_requests_simplicity()

# A goal often lists DELIVERABLES ("Feature importance/explainability", "Confusion
# matrix", ...). Substring-matching "explain" against the whole goal text turned that
# deliverable into "the user wants a simple model", which silently promoted logistic
# regression and forced it into the candidate set. This detector only fires on
# statements about the MODEL itself, and ignores deliverable / output lists.
_DELIVERABLE_HEADER_RE = re.compile(
    r"^\W*(deliverables?|outputs?|expected (outputs?|results?)|requirements?|the report (should )?(include|contain)s?|"
    r"report (should )?(include|contain)s?|include|includes|including|provide|produce|show|display|generate)\b[^\n]*:\s*$",
    re.IGNORECASE,
)
_BULLET_RE = re.compile(r"^\s*([-*\u2022\u25cf]|\d+[.)])\s+")
_INLINE_DELIVERABLE_RE = re.compile(
    r"\b(deliverables?|expected outputs?|outputs?|include|includes|including|provide|produce|report should (?:include|contain))\s*:?[^.!?;\n]*",
    re.IGNORECASE,
)
_SIMPLICITY_INTENT_RE = re.compile(
    r"(\b(simple|simpler|simplest|interpretable|explainable|transparent|white[- ]?box)\s+(model|models|algorithm|approach|classifier|regressor)\b"
    r"|\bkeep (it|the model|things)\s+simple\b"
    r"|\bprefer(?:ably)?\s+(a\s+)?(simple|simpler|interpretable|explainable|transparent)\b"
    r"|\b(model|it|results?|predictions?)\s+(must|should|needs? to|has to|have to|to)\s+be\s+(easily\s+|easy to\s+|fully\s+)?(simple|interpretable|explainable|explained|transparent|understood)\b"
    r"|\b(must|should|needs? to|has to|need to)\s+be\s+(easily\s+)?(explained|explainable|interpretable|understood)\s+to\b"
    r"|\bexplain(?:ed|able)?\s+to\s+(regulators?|auditors?|stakeholders?|non[- ]technical|business|clinicians?|customers?)\b"
    r"|\b(prioriti[sz]e|favou?r|value|emphasi[sz]e|optimi[sz]e for)\s+(simplicity|interpretability|explainability|transparency)\b"
    r"|\b(simplicity|interpretability|transparency)\s+(is|are)\s+(more\s+)?(important|a priority|key|required)\b"
    r"|\bsimple\s+and\s+(interpretable|explainable|transparent)\b)",
    re.IGNORECASE,
)


def _strip_deliverable_lists(goal: str) -> str:
    """Remove deliverable/output lists so their wording is not read as a model preference."""
    kept: List[str] = []
    in_list = False
    for line in (goal or "").splitlines():
        if _DELIVERABLE_HEADER_RE.match(line):
            in_list = True
            continue
        if in_list:
            if _BULLET_RE.match(line) or not line.strip():
                if not line.strip():
                    in_list = False
                continue
            in_list = False
        kept.append(line)
    text = "\n".join(kept)
    return _INLINE_DELIVERABLE_RE.sub(" ", text)


def goal_requests_simplicity(user_goal: str) -> bool:
    """True only when the goal asks for a simple / interpretable / explainable MODEL.
    A deliverable such as 'feature importance/explainability' does not count."""
    text = _strip_deliverable_lists(user_goal or "")
    return bool(_SIMPLICITY_INTENT_RE.search(text))

# Human-readable tiers for the same 0-6 ordering above, used by the Model
# Comparison Table (evaluate_models_node in workflow.py) so every candidate
# gets an "Interpretability" column entry. Kept alongside
# _INTERPRETABILITY_RANK so the two can never drift apart.
_INTERPRETABILITY_LABELS: Dict[int, str] = {0: "High", 1: "High", 2: "Medium", 3: "Medium", 4: "Medium", 5: "Low", 6: "Low"}


def interpretability_label(model_name: str) -> str:
    """Human-readable interpretability tier ("High"/"Medium"/"Low") for a
    trained model name, e.g. for display in the Model Comparison Table.
    Unknown model names default to the same "Medium" rank _goal_tradeoff_note
    uses for anything not in _INTERPRETABILITY_RANK."""
    rank = _INTERPRETABILITY_RANK.get(model_name, 3)
    return _INTERPRETABILITY_LABELS.get(rank, "Medium")

_RECALL_GOAL_KEYWORDS = ("recall", "false negative", "catch", "sensitivity")
_PRECISION_GOAL_KEYWORDS = ("precision", "false positive")

# Goals about how fast the model is to actually run in production, as
# opposed to how fast it was to train. See _TRAINING_COST_GOAL_KEYWORDS
# below for the training-time/compute-cost side of this — fit_seconds is
# measured for every candidate but nothing previously routed a goal like
# "fast training and low computational cost" to it.
_LATENCY_GOAL_KEYWORDS = (
    "inference latency", "inference speed", "inference time",
    "prediction speed", "prediction time", "prediction latency",
    "low latency", "real-time", "real time", "fast inference",
    "response time", "serving speed",
)

# Goals about training cost — how expensive/slow the model was to fit, not
# how fast it predicts at serving time (that's _LATENCY_GOAL_KEYWORDS).
# Unlike the latency note (which has to fall back to an algorithmic
# heuristic because per-prediction timing isn't instrumented), this one can
# use real measured fit_seconds directly from the leaderboard.
_TRAINING_COST_GOAL_KEYWORDS = (
    "fast training", "training speed", "training time", "training cost",
    "computational cost", "compute cost", "low compute", "cheap to train",
    "quick to train", "fast to train", "training efficiency",
)

# Goals about robustness/stability rather than raw leaderboard performance.
_GENERALIZATION_GOAL_KEYWORDS = (
    "generaliz", "overfit", "robust", "stable performance",
    "consistent performance", "reliable across", "not overfit",
)

# Rough *algorithmic* inference-cost ordering (lower = cheaper per
# prediction), used only to find "the cheapest-to-serve model actually
# trained this run" when the goal is about latency — same spirit as
# _INTERPRETABILITY_RANK above. This is a heuristic based on how each
# algorithm computes a prediction (e.g. one dot product vs. a kernel
# evaluated against every stored support vector), NOT a measured per-
# prediction time — this codebase doesn't currently benchmark inference
# latency for any candidate. Any note built from this must say so plainly
# rather than implying a measured number.
_INFERENCE_COST_RANK: Dict[str, int] = {
    "linear_regression": 0, "logistic_regression": 0, "ridge": 0, "lasso": 0, "elasticnet": 0,
    "decision_tree": 0, "decision_tree_regressor": 0,
    "lightgbm": 1, "lightgbm_regressor": 1,
    "random_forest": 2, "random_forest_regressor": 2,
    "adaboost": 2, "adaboost_regressor": 2,
    "gradient_boosting": 2, "gradient_boosting_regressor": 2,
    "xgboost": 2, "xgboost_regressor": 2,
    "catboost": 2, "catboost_regressor": 2,
    "mlp": 3, "mlp_regressor": 3,
    "svc_rbf": 4, "svr": 4,
    "knn": 5, "knn_regressor": 5,
}

# When a goal-aligned alternative (currently: the most interpretable model
# trained) is within this % of the metric winner on the primary metric, it
# gets promoted to `recommended_candidate` instead of just being described
# in prose. Above this threshold, `recommended_candidate` stays the winner —
# the performance gap is treated as too large to trade away silently.
#
# NOTE: was 5.0. Raised to 10.0 because on real runs the gap between the
# metric winner and the most-interpretable/cheapest-to-train alternative is
# routinely 15-30%+, so a 5% bar meant recommended_candidate silently never
# differed from best_candidate in practice — every goal-aware note above
# fired, but the promotion itself essentially never did. 10% is still a
# real bar (not "anything goes"), but this number is a judgment call, not a
# statistically derived cutoff — revisit if it's promoting alternatives you
# don't think are actually close enough.
GOAL_GAP_THRESHOLD_PCT = 10.0


def _gap_phrase(a, b) -> str:
    """Both gap conventions, labelled, so 'a 2.9% difference' (relative) and
    'scored 0.0206 worse' (absolute) can never be mistaken for the same number."""
    try:
        absolute = abs(float(a) - float(b))
        relative = absolute / abs(float(a)) * 100 if float(a) else None
    except Exception:
        return ""
    if relative is None:
        return f"{absolute:.4f} absolute"
    return f"{absolute:.4f} absolute, {relative:.1f}% relative"


def _goal_tradeoff_note(
    user_goal: str,
    ranked: List[Dict[str, Any]],
    winner: Dict[str, Any],
    gap_threshold_pct: float = GOAL_GAP_THRESHOLD_PCT,
) -> tuple:
    """
    When the user's stated goal was about simplicity/interpretability, this
    decides which model to actually surface as `recommended_candidate` —
    NOT just `best_candidate`, which stays the pure primary-metric winner
    (see candidate_sort_key in workflow.py; that selection never changes).

    It names the most interpretable model that was actually trained,
    quantifies exactly how much performance separates it from the metric
    winner, and then:
      - if that gap is within `gap_threshold_pct`, promotes the
        interpretable alternative to `recommended_candidate` — close
        enough performance that the stated preference should win, and
        the note says so.
      - if the gap is larger, `recommended_candidate` stays the winner,
        and the note explains that the performance gap was judged too
        large to trade away, while still naming the alternative so the
        user can make that call themselves.

    Returns (recommended_candidate, note). If the goal has no
    simplicity/interpretability keywords, or there's no distinct
    alternative to consider, returns (winner, "").
    """
    if not goal_requests_simplicity(user_goal):
        return winner, ""

    scored = sorted(ranked, key=lambda c: _INTERPRETABILITY_RANK.get(c.get("name"), 3))
    alt = scored[0] if scored else None
    if not alt or alt.get("name") == winner.get("name"):
        return winner, ""

    winner_score = winner.get("primary_score")
    alt_score = alt.get("primary_score")
    metric_label = _format_label(winner.get("primary_metric", "score"))
    pct = None
    if isinstance(winner_score, (int, float)) and isinstance(alt_score, (int, float)) and winner_score:
        pct = abs(winner_score - alt_score) / abs(winner_score) * 100
        gap_text = f"a difference of {_gap_phrase(winner_score, alt_score)} in {metric_label}"
    else:
        gap_text = f"a difference in {metric_label}"

    # Promotion above is decided purely by rank order (which model is
    # *relatively* more interpretable), not by how far apart the two models'
    # actual tiers are. A rank-order win from e.g. Low -> Medium is a much
    # thinner benefit than "the most interpretable model trained" sounds —
    # both tiers can still be opaque in absolute terms. Naming both tiers
    # explicitly (rather than just asserting a swap happened, or pointing
    # the reader elsewhere for the detail) lets the note carry its own
    # cost/benefit instead of requiring a cross-reference to judge it.
    winner_tier = interpretability_label(winner.get("name"))
    alt_tier = interpretability_label(alt.get("name"))
    tier_order = {"Low": 0, "Medium": 1, "High": 2}
    tier_gain = tier_order.get(alt_tier, 1) - tier_order.get(winner_tier, 1)
    if winner_tier == alt_tier:
        tier_text = (
            f"both {winner.get('name')} and {alt.get('name')} land in the same "
            f"\"{winner_tier}\" interpretability tier, so the actual transparency gain from switching is minimal"
        )
    elif tier_gain <= 1:
        tier_text = (
            f"{winner.get('name')} is \"{winner_tier}\" interpretability and {alt.get('name')} is "
            f"\"{alt_tier}\" — one tier better, not a jump to fully transparent"
        )
    else:
        tier_text = (
            f"{winner.get('name')} is \"{winner_tier}\" interpretability and {alt.get('name')} is "
            f"\"{alt_tier}\" — a substantial transparency gain"
        )

    if pct is not None and pct <= gap_threshold_pct:
        note = (
            f"Your stated goal emphasized simplicity/interpretability. {alt.get('name')} is within "
            f"{gap_text} of {winner.get('name')} on {metric_label} — close enough that it's recommended "
            f"here instead of the raw metric winner. In interpretability terms, {tier_text}, "
            f"which is what's being bought with that {gap_text} on {metric_label}."
        )
        return alt, note

    note = (
        f"Your stated goal emphasized simplicity/interpretability. {alt.get('name')} is the most "
        f"interpretable model trained this run, but {winner.get('name')} outperformed it by {gap_text}. "
        f"In interpretability terms, {tier_text}. {winner.get('name')} is still recommended because that "
        f"performance gap was judged too large to trade away here for that particular interpretability "
        f"gain — if transparency matters more to you than {gap_text}, {alt.get('name')} is the better fit "
        "for your stated goal."
    )
    return winner, note


def resolve_recommended_candidate(
    user_goal: str,
    ranked: List[Dict[str, Any]],
    winner: Dict[str, Any],
    gap_threshold_pct: float = GOAL_GAP_THRESHOLD_PCT,
) -> tuple:
    """Thin public wrapper around _goal_tradeoff_note, for callers (e.g.
    tests, or other nodes) that want the recommendation decision without
    going through the full generate_model_comparison() text pipeline."""
    return _goal_tradeoff_note(user_goal, ranked, winner, gap_threshold_pct)


def _recall_precision_goal_note(
    user_goal: str, ranked: List[Dict[str, Any]], winner: Dict[str, Any], task: str = ""
) -> str:
    """
    Mirrors _goal_tradeoff_note() above, but for goals stated in terms of
    recall or precision. The winner is always picked on the run's configured
    primary_metric (see candidate_sort_key in workflow.py) — if that metric
    isn't recall/precision, a goal asking for one of those gets no automatic
    say in which model wins. This note makes that trade-off visible instead
    of silently reporting a winner that was picked on a different metric.

    IMPORTANT: this codebase always computes recall/precision as a
    macro-average across every class (see compute_supervised_metrics in
    workflow.py) — there is no per-run concept of a single "positive class",
    even for binary tasks (sklearn's average='macro' is used deliberately to
    stay label-agnostic). So this note — and the LLM polish pass downstream
    — must never claim the goal was about "the positive class"; for a
    multiclass task in particular that phrase is simply inaccurate.
    """
    goal_lower = (user_goal or "").lower()
    if any(k in goal_lower for k in _RECALL_GOAL_KEYWORDS):
        metric_key, metric_word = "recall", "recall"
    elif any(k in goal_lower for k in _PRECISION_GOAL_KEYWORDS):
        metric_key, metric_word = "precision", "precision"
    else:
        return ""

    winner_metric = str(winner.get("primary_metric", ""))
    if metric_key in winner_metric.lower():
        # The run was already ranked by this metric — no mismatch to report.
        return ""

    candidates_with_metric = [
        c for c in ranked
        if isinstance((c.get("metrics") or {}).get(metric_key), (int, float))
    ]
    if not candidates_with_metric:
        return ""
    best_on_metric = max(candidates_with_metric, key=lambda c: c["metrics"][metric_key])
    winner_value = (winner.get("metrics") or {}).get(metric_key)
    best_value = best_on_metric["metrics"][metric_key]

    averaged_across = " (averaged across all classes, not a single 'positive' class)" if task == "multiclass_classification" else " (macro-averaged across classes)"

    if best_on_metric.get("name") == winner.get("name"):
        if isinstance(winner_value, (int, float)):
            return (
                f"Your stated goal emphasized {metric_word}. {winner.get('name')} also happens to have "
                f"the best {metric_word}{averaged_across} among evaluated models ({winner_value:.4f}), "
                "so this run's winner and your stated goal agree."
            )
        return ""

    ranked_metric_label = _format_label(winner.get("primary_metric", "score"))
    gap = None
    if isinstance(winner_value, (int, float)) and isinstance(best_value, (int, float)):
        gap = best_value - winner_value

    gap_text = f" by {gap:.4f}" if isinstance(gap, (int, float)) else ""
    return (
        f"Your stated goal emphasized {metric_word}{averaged_across}, but this run ranked models by "
        f"{ranked_metric_label}, not {metric_word}. {best_on_metric.get('name')} had the best {metric_word} "
        f"in this run ({best_value:.4f}){gap_text} ahead of {winner.get('name')}"
        f"{f' ({winner_value:.4f})' if isinstance(winner_value, (int, float)) else ''}, but wasn't selected "
        f"because ranking was based on {ranked_metric_label}. If {metric_word} matters more than "
        f"{ranked_metric_label} for your use case, {best_on_metric.get('name')} is the better fit for your "
        "stated goal."
    )


def _latency_goal_note(
    user_goal: str,
    ranked: List[Dict[str, Any]],
    winner: Dict[str, Any],
    gap_threshold_pct: float = GOAL_GAP_THRESHOLD_PCT,
) -> tuple:
    """
    Mirrors _goal_tradeoff_note(), but for goals about inference/prediction
    latency. IMPORTANT: this run never measured per-prediction latency for
    any candidate — there is no timing instrumentation around .predict() the
    way fit_seconds instruments .fit(). So this can only reason from each
    model's known algorithmic inference cost (_INFERENCE_COST_RANK), and the
    note says exactly that instead of implying a benchmarked number.

    Returns (recommended_candidate, note). If the goal has no latency
    keywords, or every trained candidate ties on inference cost, returns
    (winner, "").
    """
    if not any(k in (user_goal or "").lower() for k in _LATENCY_GOAL_KEYWORDS):
        return winner, ""

    scored = sorted(ranked, key=lambda c: _INFERENCE_COST_RANK.get(c.get("name"), 3))
    alt = scored[0] if scored else None
    if not alt or alt.get("name") == winner.get("name"):
        return winner, ""

    winner_score = winner.get("primary_score")
    alt_score = alt.get("primary_score")
    metric_label = _format_label(winner.get("primary_metric", "score"))
    pct = None
    if isinstance(winner_score, (int, float)) and isinstance(alt_score, (int, float)) and winner_score:
        pct = abs(winner_score - alt_score) / abs(winner_score) * 100
        gap_text = f"a difference of {_gap_phrase(winner_score, alt_score)} in {metric_label}"
    else:
        gap_text = f"a difference in {metric_label}"

    caveat = (
        "This run didn't measure actual per-prediction latency, so this is based on "
        "each algorithm's typical inference cost, not a benchmarked time"
    )
    winner_size = winner.get("model_size_bytes")
    alt_size = alt.get("model_size_bytes")
    size_text = ""
    if isinstance(winner_size, (int, float)) and isinstance(alt_size, (int, float)) and alt_size < winner_size:
        size_text = (
            f" {alt.get('name')}'s serialized model is also smaller ({alt_size:,} bytes vs. "
            f"{winner_size:,} bytes), consistent with cheaper inference."
        )

    if pct is not None and pct <= gap_threshold_pct:
        note = (
            f"Your stated goal emphasized inference speed/latency. {alt.get('name')} is typically far "
            f"cheaper to run per-prediction than {winner.get('name')} (a kernel or distance-based method), "
            f"and is within {gap_text} of it on {metric_label} — close enough that it's recommended here "
            f"instead of the raw metric winner. {caveat}.{size_text}"
        )
        return alt, note

    note = (
        f"Your stated goal emphasized inference speed/latency. {alt.get('name')} is the cheapest model "
        f"to run per-prediction among those trained this run, but {winner.get('name')} outperformed it by "
        f"{gap_text}. {winner.get('name')} is still recommended because that performance gap was judged "
        f"too large to trade away here — if latency matters more to you than {gap_text}, {alt.get('name')} "
        f"is the better fit for your stated goal. {caveat}.{size_text}"
    )
    return winner, note


def _training_cost_goal_note(
    user_goal: str,
    ranked: List[Dict[str, Any]],
    winner: Dict[str, Any],
    gap_threshold_pct: float = GOAL_GAP_THRESHOLD_PCT,
) -> tuple:
    """
    Mirrors _goal_tradeoff_note(), but for goals about training time/compute
    cost (e.g. "fast training and low computational cost"). Unlike
    _latency_goal_note, this doesn't need a heuristic — fit_seconds is
    measured for every trained candidate, so the "cheapest to train"
    alternative is picked from real data.

    Returns (recommended_candidate, note). If the goal has no training-cost
    keywords, if no trained candidate has a usable fit_seconds, or every
    candidate ties on it, returns (winner, "").
    """
    if not any(k in (user_goal or "").lower() for k in _TRAINING_COST_GOAL_KEYWORDS):
        return winner, ""

    timed = [c for c in ranked if isinstance(c.get("fit_seconds"), (int, float))]
    if not timed:
        return winner, (
            "Your stated goal emphasized training speed/compute cost, but no training time was "
            "recorded for any candidate this run, so that can't be assessed here."
        )

    alt = min(timed, key=lambda c: c["fit_seconds"])
    if alt.get("name") == winner.get("name"):
        return winner, (
            f"Your stated goal emphasized training speed/compute cost. {winner.get('name')} also had "
            f"the fastest training time among evaluated models ({winner.get('fit_seconds'):.2f}s), so "
            "this run's winner and your stated goal agree."
        )

    winner_score = winner.get("primary_score")
    alt_score = alt.get("primary_score")
    metric_label = _format_label(winner.get("primary_metric", "score"))
    pct = None
    if isinstance(winner_score, (int, float)) and isinstance(alt_score, (int, float)) and winner_score:
        pct = abs(winner_score - alt_score) / abs(winner_score) * 100
        gap_text = f"a difference of {_gap_phrase(winner_score, alt_score)} in {metric_label}"
    else:
        gap_text = f"a difference in {metric_label}"

    winner_time = winner.get("fit_seconds")
    alt_time = alt.get("fit_seconds")
    time_text = (
        f"{alt_time:.2f}s vs. {winner_time:.2f}s"
        if isinstance(winner_time, (int, float)) and isinstance(alt_time, (int, float))
        else "a shorter training time"
    )

    if pct is not None and pct <= gap_threshold_pct:
        note = (
            f"Your stated goal emphasized training speed/compute cost. {alt.get('name')} trained much "
            f"faster than {winner.get('name')} ({time_text}), and is within {gap_text} of it on "
            f"{metric_label} — close enough that it's recommended here instead of the raw metric winner."
        )
        return alt, note

    note = (
        f"Your stated goal emphasized training speed/compute cost. {alt.get('name')} was the fastest "
        f"model to train this run ({time_text}), but {winner.get('name')} outperformed it by {gap_text}. "
        f"{winner.get('name')} is still recommended because that performance gap was judged too large to "
        f"trade away here — if training cost matters more to you than {gap_text}, {alt.get('name')} is "
        "the better fit for your stated goal."
    )
    return winner, note


def _generalization_instability(candidate: Dict[str, Any]) -> Optional[tuple]:
    """
    Returns (instability_score, detail_str) for a leaderboard row — lower
    instability_score = more evidence the model generalizes consistently.
    Prefers the coefficient of variation across CV folds (cv_mean_score /
    cv_std_score); falls back to the train/test gap in fit_diagnostics when
    no transparency CV pass ran for this candidate. Returns None if neither
    signal is available (nothing to compare, so callers should skip this
    candidate rather than guess).

    Mirrors the same fallback order as _cv_stability_component() above, kept
    as a separate small helper here since that function is scoped to scoring
    a single winner, not comparing across candidates.
    """
    metrics = candidate.get("metrics") or {}
    cv_mean = metrics.get("cv_mean_score")
    cv_std = metrics.get("cv_std_score")
    if isinstance(cv_mean, (int, float)) and isinstance(cv_std, (int, float)) and cv_mean:
        cov = abs(cv_std / cv_mean)
        return cov, f"cross-validated score varied {cov * 100:.1f}% across folds (std {cv_std:.4f})"

    fit_diag = candidate.get("fit_diagnostics") or {}
    gap = fit_diag.get("gap")
    if isinstance(gap, (int, float)):
        return abs(gap), f"a train/test gap of {abs(gap):.4f} on the primary metric"

    return None


def _generalization_goal_note(
    user_goal: str,
    ranked: List[Dict[str, Any]],
    winner: Dict[str, Any],
    gap_threshold_pct: float = GOAL_GAP_THRESHOLD_PCT,
) -> tuple:
    """
    Mirrors _goal_tradeoff_note(), but for goals about generalizing well /
    avoiding overfitting. Uses real per-candidate evidence already computed
    during training — CV fold variance, or the train/test gap as a fallback
    (see _generalization_instability) — instead of silently reporting the
    raw metric winner with no comment on stability.

    Returns (recommended_candidate, note). Returns (winner, "") if the goal
    has no generalization keywords, or if no trained candidate has any
    stability signal available to compare (this codebase skips the
    transparency CV pass above TRANSPARENCY_CV_MAX_ROWS rows, so on a large
    dataset with no fit_diagnostics either, there may genuinely be nothing
    to say — that's reported honestly rather than fabricated).
    """
    if not any(k in (user_goal or "").lower() for k in _GENERALIZATION_GOAL_KEYWORDS):
        return winner, ""

    scored = []
    for c in ranked:
        result = _generalization_instability(c)
        if result is not None:
            scored.append((c, result[0], result[1]))
    if not scored:
        return winner, (
            "Your stated goal emphasized generalization/avoiding overfitting, but no cross-validation "
            "variance or train/test gap was available for any trained model this run, so that can't be "
            "assessed here."
        )

    scored.sort(key=lambda t: t[1])
    alt, alt_instability, alt_detail = scored[0]

    winner_result = _generalization_instability(winner)

    if alt.get("name") == winner.get("name"):
        detail = winner_result[1] if winner_result else alt_detail
        return winner, (
            f"Your stated goal emphasized generalization/avoiding overfitting. {winner.get('name')} also "
            f"had the most stable performance among evaluated models ({detail}), so this run's winner and "
            "your stated goal agree."
        )

    winner_score = winner.get("primary_score")
    alt_score = alt.get("primary_score")
    metric_label = _format_label(winner.get("primary_metric", "score"))
    pct = None
    if isinstance(winner_score, (int, float)) and isinstance(alt_score, (int, float)) and winner_score:
        pct = abs(winner_score - alt_score) / abs(winner_score) * 100
        gap_text = f"a difference of {_gap_phrase(winner_score, alt_score)} in {metric_label}"
    else:
        gap_text = f"a difference in {metric_label}"

    overfit_flag = ""
    if (winner.get("fit_diagnostics") or {}).get("overfitting_detected"):
        overfit_flag = f" {winner.get('name')} also showed a flagged overfitting gap on its own train/test comparison."

    if pct is not None and pct <= gap_threshold_pct:
        note = (
            f"Your stated goal emphasized generalization/avoiding overfitting. {alt.get('name')} showed "
            f"more stable performance than {winner.get('name')} ({alt_detail}), and is within {gap_text} "
            f"of it on {metric_label} — close enough that it's recommended here instead of the raw metric "
            f"winner.{overfit_flag}"
        )
        return alt, note

    note = (
        f"Your stated goal emphasized generalization/avoiding overfitting. {alt.get('name')} showed the "
        f"most stable performance among evaluated models ({alt_detail}), but {winner.get('name')} "
        f"outperformed it by {gap_text}. {winner.get('name')} is still recommended because that "
        f"performance gap was judged too large to trade away here — if stability matters more to you "
        f"than {gap_text}, {alt.get('name')} is the better fit for your stated goal.{overfit_flag}"
    )
    return winner, note


def generate_model_comparison(
    *,
    task: str,
    leaderboard: List[Dict[str, Any]],
    rejected_candidates: Optional[List[Dict[str, Any]]] = None,
    user_goal: str = "",
    model_recommendations: Optional[List[Dict[str, Any]]] = None,
    selected_models: Optional[List[str]] = None,
) -> tuple:
    """
    Produces the "why this model won" explanation after training, AND
    decides `recommended_candidate` — which may differ from the pure
    primary_score winner when the stated goal favors an alternative that's
    close enough on performance (see resolve_recommended_candidate /
    GOAL_GAP_THRESHOLD_PCT). `best_candidate` (computed separately in
    compare_models_node via candidate_sort_key) never changes; this is the
    second, goal-aware pick sitting alongside it.

    Deterministic first (always correct, always available), then an
    optional LLM polish pass with the same fall-back-safe pattern as above.

    When `model_recommendations` (the list shown to the user in the Manual
    mode picker) and `selected_models` (what they actually picked) are
    provided, this also calls out:
      - models the user force-selected despite a "not recommended" flag —
        confirming or contradicting the original concern with real numbers.
      - models that WERE recommended but the user didn't train — so the
        explanation still teaches something even about the road not taken.

    Returns (explanation_text, recommended_candidate).
    """
    if not leaderboard:
        return "No models were successfully trained, so no comparison is available.", None

    ranked = _rank_leaderboard(leaderboard)
    winner = ranked[0]
    winner_name = winner.get("name", "the top model")
    winner_metric = winner.get("primary_metric", "score")
    winner_score = winner.get("primary_score")

    metric_explainer = _explain_metric(winner_metric)
    metric_intro = (
        f"Models were ranked by {_format_label(winner_metric)}"
        + (f" — {metric_explainer}." if metric_explainer else ".")
    )

    lines = [
        metric_intro,
        f"{winner_name} was selected as the best model "
        f"({winner_metric} = {winner_score:.4f})." if isinstance(winner_score, (int, float))
        else f"{winner_name} was selected as the best model."
    ]

    for other in ranked[1:4]:
        name = other.get("name")
        score = other.get("primary_score")
        if name and isinstance(score, (int, float)) and isinstance(winner_score, (int, float)):
            # `winner` is ranked[0] under _rank_leaderboard's direction-aware
            # ordering, so every other candidate is objectively worse on
            # this same metric — no need to re-derive a "better"/"worse"
            # label from a raw subtraction (which was previously backwards
            # for lower-is-better metrics like RMSE).
            lines.append(f"{name} scored {_gap_phrase(winner_score, score)} worse on {winner_metric}.")

    if rejected_candidates:
        failed_names = [c.get("name") for c in rejected_candidates if c.get("name")]
        if failed_names:
            lines.append(f"{', '.join(failed_names[:3])} failed to train and were excluded — see run warnings for details.")

    # Each of these four independently checks the SAME original `winner`
    # against `user_goal` and may propose a goal-aligned alternative to
    # promote to `recommended_candidate`. In the common case only one goal
    # family is actually present in user_goal, so only one of these returns
    # a non-empty note/alternative. In the rare case a goal mentions more
    # than one of these at once (e.g. "simple and fast to train"), all
    # applicable notes are still surfaced, but only the first one in this
    # priority order (simplicity > generalization > latency > training cost)
    # gets to change recommended_candidate — silently letting the last one
    # win would make the outcome depend on an arbitrary ordering instead of
    # a clear rule.
    recommended_candidate, goal_note = _goal_tradeoff_note(user_goal, ranked, winner)
    if goal_note:
        lines.append(goal_note)

    generalization_candidate, generalization_note = _generalization_goal_note(user_goal, ranked, winner)
    if generalization_note:
        lines.append(generalization_note)
    if recommended_candidate.get("name") == winner.get("name") and generalization_candidate.get("name") != winner.get("name"):
        recommended_candidate = generalization_candidate

    latency_candidate, latency_note = _latency_goal_note(user_goal, ranked, winner)
    if latency_note:
        lines.append(latency_note)
    if recommended_candidate.get("name") == winner.get("name") and latency_candidate.get("name") != winner.get("name"):
        recommended_candidate = latency_candidate

    training_cost_candidate, training_cost_note = _training_cost_goal_note(user_goal, ranked, winner)
    if training_cost_note:
        lines.append(training_cost_note)
    if recommended_candidate.get("name") == winner.get("name") and training_cost_candidate.get("name") != winner.get("name"):
        recommended_candidate = training_cost_candidate

    recall_precision_note = _recall_precision_goal_note(user_goal, ranked, winner, task)
    if recall_precision_note:
        lines.append(recall_precision_note)

    # ── Fold in recommendation context, if the caller has it ────────────────
    if model_recommendations:
        rec_by_key = {r.get("model"): r for r in model_recommendations if r.get("model")}
        trained_keys = {c.get("name") for c in ranked if c.get("name")}
        selected_keys = set(selected_models or []) or trained_keys

        # Force-included despite a "not recommended" flag — say whether the
        # concern held up, using the trained model's actual rank.
        for key in selected_keys:
            rec = rec_by_key.get(key)
            if not rec or rec.get("recommended", True):
                continue
            trained_row = next((c for c in ranked if c.get("name") == key), None)
            if not trained_row:
                continue
            rank_idx = ranked.index(trained_row)
            reason = rec.get("reason", "")
            if rank_idx == 0:
                lines.append(
                    f"{key} wasn't recommended upfront ({reason}) but ended up winning anyway on this dataset."
                )
            else:
                lines.append(
                    f"{key} wasn't recommended upfront ({reason}); it trained but ranked #{rank_idx + 1}, "
                    "consistent with that concern."
                )

        # Recommended models the user skipped — mention them all (capped at
        # 3 to keep the explanation readable). Previously this only named
        # the single highest-confidence skip, so if e.g. both XGBoost and
        # Random Forest were recommended-but-skipped, XGBoost (usually the
        # higher-confidence pick) would be the only one mentioned and Random
        # Forest would silently disappear from the report with no
        # explanation at all.
        skipped_recommended = [
            r for r in model_recommendations
            if r.get("recommended") and r.get("model") not in selected_keys
        ]
        if skipped_recommended:
            skipped_recommended.sort(key=lambda r: r.get("confidence", 0), reverse=True)
            shown, remainder = skipped_recommended[:3], skipped_recommended[3:]
            for skip in shown:
                lines.append(
                    f"{skip.get('display_name', skip.get('model'))} was recommended but not "
                    f"trained this run ({skip.get('reason', '')}) — worth trying in a future run."
                )
            if remainder:
                names = ", ".join(r.get("display_name", r.get("model")) for r in remainder)
                lines.append(f"Also recommended but not trained: {names}.")

    heuristic_text = " ".join(lines)

    try:
        from graph.supervisor import build_training_llm

        llm = build_training_llm()
        prompt = f"""You are an ML data scientist summarizing a model comparison for a user.
Task: {task}
User goal: {user_goal or "not specified"}
Leaderboard (best first): {json.dumps([
            {"name": c.get("name"), "primary_metric": c.get("primary_metric"), "primary_score": c.get("primary_score")}
            for c in ranked[:5]
        ])}
Additional context to weave in naturally, if present: {heuristic_text}

Write a short (3-6 sentence) plain-English explanation of why the top model was chosen
over the others, referencing the actual metric values. ALWAYS state which metric was used
to rank models and why (don't drop this even if you rephrase it). If the additional context
mentions a model that wasn't recommended but was trained anyway, one or more recommended models
that were skipped, or a goal-vs-performance trade-off note, include ALL of them by name — don't
drop any to save space. It's exactly what the user wants to know. Be concrete, not generic.
Do NOT refer to a "positive class" or assume this is a binary problem unless Task is literally
"binary_classification" — for "{task}", precision/recall/F1 are macro-averaged across every
class in this codebase, not computed against one designated positive class, so describe them
that way (e.g. "recall averaged across classes") instead of inventing a positive-class framing.
Reply with ONLY the explanation text, no markdown, no preamble."""
        response = llm.invoke(prompt)
        content = str(getattr(response, "content", response)).strip()
        if content:
            return content, recommended_candidate
    except Exception:
        pass

    return heuristic_text, recommended_candidate

# ── Per-model structured explanation (target/preprocessing/reason/tuning/
# strengths/weaknesses) attached directly onto every leaderboard row, not
# just the winner — this is what the Decision Panel and model detail view
# read from (row.explanation / row.strengths / row.weaknesses / row.tuning_note).

_LOWER_IS_BETTER_METRICS = {"rmse", "mse", "mae"}


def _rank_leaderboard(leaderboard: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Sort leaderboard rows best-first using each row's own primary_metric,
    respecting metric direction — lower-is-better for rmse/mse/mae, higher-
    is-better for everything else (accuracy, f1, r2, roc_auc, silhouette,
    etc.).

    BUGFIX: callers here used to sort with
    `key=lambda c: -(c.get("primary_score") or 0)`, which always treats a
    higher raw primary_score as better. That's backwards for lower-is-better
    metrics: on a regression run it put the model with the WORST (highest)
    RMSE first instead of the best (lowest) — e.g. an MLP at RMSE=0.4087
    would rank above a CatBoost at RMSE=0.2545. See candidate_sort_key() in
    workflow.py, which already handles this correctly for
    best_candidate/state["leaderboard"] order; this mirrors that logic for
    callers here that only have the leaderboard list, not the task string.
    """
    if not leaderboard or "primary_score" not in leaderboard[0]:
        return leaderboard

    def _key(c: Dict[str, Any]) -> float:
        score = c.get("primary_score") or 0
        metric = str(c.get("primary_metric", "")).lower()
        return -score if metric in _LOWER_IS_BETTER_METRICS else score

    return sorted(leaderboard, key=_key, reverse=True)

_STRENGTHS_WEAKNESSES: Dict[str, Dict[str, List[str]]] = {
    "logistic_regression": {
        "strengths": ["Highly interpretable coefficients", "Fast to train", "Stable on small-to-medium datasets"],
        "weaknesses": ["Cannot capture non-linear feature interactions", "Sensitive to multicollinearity", "Assumes a linear decision boundary"],
    },
    "linear_regression": {
        "strengths": ["Highly interpretable", "Fast training", "No tunable hyperparameters to get wrong"],
        "weaknesses": ["Cannot model strong nonlinear relationships", "Sensitive to multicollinearity", "Assumes a linear relationship between features and target"],
    },
    "ridge": {
        "strengths": ["Handles correlated/multicollinear features well", "Still fast and interpretable", "Reduces overfitting versus plain linear regression"],
        "weaknesses": ["Still fundamentally linear", "Regularization strength needs tuning to get right"],
    },
    "lasso": {
        "strengths": ["Performs automatic feature selection", "Interpretable", "Good when only a few features matter"],
        "weaknesses": ["Can under-select correlated groups of useful features", "Still linear"],
    },
    "elasticnet": {
        "strengths": ["Balances Ridge and Lasso behaviour", "Handles correlated features better than Lasso alone"],
        "weaknesses": ["Two regularization parameters to tune instead of one", "Still linear"],
    },
    "decision_tree": {
        "strengths": ["Fully human-readable rules", "Handles mixed feature types natively", "No scaling required"],
        "weaknesses": ["Prone to overfitting on training data", "Unstable — small data changes can change the tree a lot"],
    },
    "random_forest": {
        "strengths": ["Robust to outliers and noise", "Rarely overfits badly", "Little preprocessing needed"],
        "weaknesses": ["Less interpretable than a single tree", "Larger model size", "Slower at prediction time than linear models"],
    },
    "gradient_boosting": {
        "strengths": ["Strong on structured/tabular data", "Captures non-linear patterns well"],
        "weaknesses": ["Slower to train", "More sensitive to hyperparameter choices", "Easier to overfit than Random Forest if untuned"],
    },
    "adaboost": {
        "strengths": ["Simple, few hyperparameters to tune", "Often strong with shallow, fast weak learners", "Less prone to overfitting than a single deep tree"],
        "weaknesses": ["Sensitive to outliers and noisy labels — misclassified points get up-weighted each round", "Usually loses to Gradient Boosting/XGBoost on larger, cleaner tabular data"],
    },
    "xgboost": {
        "strengths": ["Often top-ranked on tabular data", "Handles missing values natively", "Fast, parallelized training"],
        "weaknesses": ["Many hyperparameters to tune for best results", "Less interpretable than linear models"],
    },
    "lightgbm": {
        "strengths": ["Very fast on large datasets", "Handles high-cardinality categoricals well"],
        "weaknesses": ["Can overfit small datasets if untuned", "Less interpretable"],
    },
    "catboost": {
        "strengths": ["Handles categorical features without manual encoding", "Strong default settings out of the box"],
        "weaknesses": ["Slower training than LightGBM on very large data", "Less interpretable"],
    },
    "svc_rbf": {
        "strengths": ["Effective on clean, small-to-medium datasets", "Finds a robust margin between classes"],
        "weaknesses": ["Scales poorly to large datasets", "No natural feature importances"],
    },
    "svr": {
        "strengths": ["Precise on small, low-noise datasets"],
        "weaknesses": ["Scales poorly with more rows", "Little insight into which features drive predictions"],
    },
    "knn": {
        "strengths": ["Simple, no training phase", "Effective on low-dimensional data"],
        "weaknesses": ["Prediction slows down as data grows", "Degrades in high-dimensional feature spaces"],
    },
    "mlp": {
        "strengths": ["Can model complex nonlinear patterns"],
        "weaknesses": ["Needs more data and careful tuning", "Usually loses to gradient boosting on small tabular data", "Least interpretable option"],
    },
}


def _sw_lookup(model_name: str) -> Dict[str, List[str]]:
    base = (model_name or "").replace("_regressor", "").replace("ovr_", "")
    return _STRENGTHS_WEAKNESSES.get(base) or _STRENGTHS_WEAKNESSES.get(model_name or "") or {
        "strengths": ["Captures patterns specific to this dataset."],
        "weaknesses": ["Behaviour on new/unseen data should be validated further."],
    }


def _format_label(name: str) -> str:
    return str(name or "").replace("_", " ").strip().upper() if str(name).lower() in {"rmse", "mae", "mse", "r2"} else str(name or "").replace("_", " ").title()


def _tuning_note(row: Dict[str, Any], ranked: List[Dict[str, Any]]) -> str:
    if row.get("tuning_performed"):
        return (
            f"Tuned via randomized search over {row.get('tuning_trials', 0)} candidate settings, "
            f"validated with {row.get('tuning_cv_folds', 0)}-fold cross-validation."
        )

    reason = row.get("tuning_skipped_reason")
    label = _format_label(row.get("name"))
    if reason == "no_search_space":
        return f"Not tuned — {label} has no meaningful hyperparameters worth searching, so its fixed defaults were used."
    if reason == "budget_exhausted":
        return (
            f"Not tuned this run — {label}'s own tuning time slice (a guaranteed minimum, "
            f"plus any unused time banked forward from earlier candidates) ran out before a "
            f"search could complete, so it fell back to its fixed default settings."
        )
    if reason == "tuning_timed_out":
        return (
            f"A tuning attempt for {label} exceeded its time budget partway through and was "
            f"abandoned, so it fell back to its fixed default settings."
        )
    if reason == "dataset_size_out_of_range":
        return f"Not tuned — dataset size fell outside the range this run considered safe to tune automatically, so {label} used its fixed defaults."
    if reason == "tuning_failed":
        return f"A tuning attempt for {label} failed partway through, so it fell back to its fixed default settings."
    if reason == "disabled_for_run":
        return f"Hyperparameter tuning was turned off for this run — {label} used its fixed default settings."

    base = (row.get("name") or "").replace("_regressor", "")
    if base in {"linear_regression", "logistic_regression"}:
        alt = next((c for c in ranked if c is not row and (c.get("name") or "").replace("_regressor", "") in {"ridge", "lasso", "elasticnet"}), None)
        note = f"Not necessary for {label} — it has no major tunable hyperparameters."
        if alt:
            note += f" If {alt.get('name')} were selected instead, tuning its regularization strength could be beneficial."
        return note
    return "This model wasn't tuned this run (fixed default settings were used)."


def _format_hard_corrections(hard_corrections: Optional[List[Dict[str, Any]]]) -> str:
    if not hard_corrections:
        return ""
    lines = ["Auto-corrected settings (objectively invalid combinations, not judgment calls):"]
    for c in hard_corrections:
        lines.append(f"  - {c.get('field')}: {c.get('was')!r} -> {c.get('now')!r} — {c.get('reason')}")
    return "\n".join(lines)


def _format_methodology_notes(notes: Optional[List[str]]) -> str:
    if not notes:
        return ""
    return "Evaluation methodology (facts about this run):\n" + "\n".join(f"  - {n}" for n in notes)


def _format_diagnostics_notes(notes: Optional[List[str]]) -> str:
    if not notes:
        return ""
    return "Data diagnostics, leakage risks and limitations:\n" + "\n".join(f"  - {n}" for n in notes)


def _format_soft_flags(soft_flags: Optional[List[Dict[str, Any]]]) -> str:
    if not soft_flags:
        return ""
    lines = ["Advisory notes (judgment calls — respected as chosen, not changed):"]
    for f in soft_flags:
        lines.append(f"  - {f.get('field')}={f.get('value')!r}: {f.get('note')}")
    return "\n".join(lines)


def _format_fit_diagnoses(fit_diagnosis_lines: Optional[List[str]]) -> str:
    if not fit_diagnosis_lines:
        return ""
    return "Model fit diagnostics:\n" + "\n".join(f"  - {line}" for line in fit_diagnosis_lines)


def _format_dataset_studio_flags(flags: Optional[List[Dict[str, Any]]]) -> str:
    if not flags:
        return ""
    labels = {
        "dead_effect": "Had no effect",
        "redundancy": "Redundant with pipeline settings",
        "goal_relevance": "Worth double-checking",
    }
    lines = ["Dataset Studio edits (applied before this run's task/target were known):"]
    for f in flags:
        label = labels.get(f.get("kind"), f.get("kind"))
        lines.append(f"  - [{label}] {f.get('note')}")
    return "\n".join(lines)


def _format_goal_alignment_notes(notes: Optional[List[Dict[str, Any]]]) -> str:
    """
    Renders only the mismatches (aligned=True entries are already what the
    report's other sections describe, so repeating "you asked for X and got
    X" would just be noise). Distinct from _format_soft_flags: these are
    specifically about a gap between what the USER manually picked and what
    the supervisor independently chose for the same field, not the model's
    own judgment calls on fields the user never touched.
    """
    if not notes:
        return ""
    # Entries are normally dicts {field, note, aligned}, but workflow.py also appends PLAIN STRINGS
    # (goal-scoping notes from _apply_goal_scope, and possibly metric_override_note / goal-task mismatch
    # notes). Calling .get() on those raised "AttributeError: 'str' object has no attribute 'get'" and
    # killed the report LLM on every simplicity-goal run. Accept both shapes.
    mismatches = [n for n in notes if isinstance(n, str) or (isinstance(n, dict) and not n.get("aligned"))]
    if not mismatches:
        return ""
    lines = ["Goal alignment check (your picks vs. what this run actually used):"]
    for n in mismatches:
        if isinstance(n, str):
            lines.append(f"  - {n}")
        else:
            lines.append(f"  - {n.get('field')}: {n.get('note')}")
    return "\n".join(lines)


def _polynomial_enabled(value: Any) -> bool:
    """polynomial_features arrives as a dict ({"enabled": False, "degree": 2}) from some call
    sites and as a plain bool from others. A non-empty dict is always truthy, so test the
    "enabled" flag instead; otherwise the check behaves differently per decision arm."""
    if isinstance(value, dict):
        return bool(value.get("enabled"))
    return bool(value)


_RESTATABLE_LABELS = {"claims scaling", "claims categorical encoding", "claims missing-value imputation"}


def _narrative_contradicts_facts(
    text: str,
    *,
    reduction_plan: Optional[List[str]],
    feature_plan: Optional[List[str]],
    decision_fields: Dict[str, Any],
    tuning_outcomes: Optional[List[Dict[str, Any]]],
    run_facts: Optional[Dict[str, Any]] = None,
    best_model_name: Optional[str] = None,
    ground_truth: str = "",
) -> Optional[str]:
    """Return a short reason if the LLM narrative claims something the run did not do.

    ground_truth: the text the writer was given. For the plan-restating labels (scaling / encoding / imputation) a
    sentence that merely repeats a step the ground truth itself states is not an invention.

    Checked per sentence; sentences that negate the claim ("was not tuned") are ignored.
    """
    neg = re.compile(r"\b(not|no|never|without|skipped|wasn't|weren't|didn't|did not|isn't|none)\b", re.I)
    red_plan = " ".join(reduction_plan or []).lower()
    feat_plan = " ".join(feature_plan or []).lower()
    tuned_any = any(t.get("tuning_performed") for t in (tuning_outcomes or []))
    scaling = str(decision_fields.get("scaling_method", "")).lower()
    checks = [
        ("claims PCA/dimensionality reduction", re.compile(r"\bPCA\b|principal component|dimensionality reduction", re.I),
         bool(red_plan.strip()) and ("pca" in red_plan or "reduc" in red_plan or "svd" in red_plan)),
        ("claims hyperparameter tuning", re.compile(r"\btuned\b|hyperparameter tuning|hyperparameter search", re.I),
         tuned_any or tuning_outcomes is None),
        ("claims scaling", re.compile(r"\bscal(?:ed|ing)\b|standardi[sz]", re.I),
         not scaling.startswith("none") and scaling not in ("", "skipped")),
        ("claims engineered features", re.compile(r"engineered|feature engineering|interaction features|polynomial", re.I),
         bool(feat_plan.strip()) or bool(decision_fields.get("feature_interactions")) or _polynomial_enabled(decision_fields.get("polynomial_features"))),
    ]
    facts = run_facts or {}
    # "balanced class weights across all models" is only true if every candidate took the weighting.
    checks.append((
        "claims class weighting was applied to all models",
        re.compile(r"(class[- ]weight|balanced|imbalance)[^.]{0,80}\b(all|every|each)\b[^.]{0,20}model"
                   r"|\b(all|every|each)\b[^.]{0,20}model[^.]{0,80}(class[- ]weight|balanced|imbalance)", re.I),
        not facts.get("class_weight_not_applied"),
    ))
    if "categorical_features" in facts:
        checks.append(("claims categorical encoding", re.compile(r"one-hot|encod", re.I),
                       int(facts["categorical_features"]) > 0))
    if "missing_cells" in facts:
        checks.append(("claims missing-value imputation", re.compile(r"imput", re.I),
                       int(facts["missing_cells"]) > 0))
    # The writer cannot verify leakage, so it must never assert "no leakage" unless the caller
    # explicitly passes leakage_concerns == 0 (a report can flag concerns the writer never saw).
    _no_leak = re.compile(r"\bno\b[^.]{0,30}leak|leak\w*[^.]{0,30}(?:not|wasn't|was not)\s+(?:detected|found)", re.I)
    if facts.get("leakage_concerns") != 0 and _no_leak.search(text):
        return "asserts that no data leakage exists"
    # PER-MODEL tuning check. The run-level check above only asks "was ANY model
    # tuned?", so "LightGBM was selected after hyperparameter tuning" slipped through
    # whenever a different model (e.g. random_forest) had been tuned while LightGBM
    # had fallen back to default hyperparameters. A sentence that makes a tuning claim
    # and names (or, via "the selected/final model", implies) an UNTUNED model is rejected.
    _tune_claim = re.compile(r"\btuned\b|\btuning\b|hyperparameter\s+(?:tuning|search|optimi[sz]ation)", re.I)
    _alias_extra = {
        "xgboost": ["xgb"], "lightgbm": ["lgbm", "light gbm"], "catboost": ["cat boost"],
        "random_forest": ["rf"], "logistic_regression": ["logreg"],
        "svc_rbf": ["svm", "svc"], "knn": ["k-nearest neighbors", "k-nearest neighbours", "k nearest neighbors"],
    }
    _outcomes = {str(t.get("name")): bool(t.get("tuning_performed")) for t in (tuning_outcomes or []) if t.get("name")}

    def _mentions(sentence: str, model_name: str) -> bool:
        aliases = {model_name.lower(), model_name.lower().replace("_", " ")} | set(_alias_extra.get(model_name.lower(), []))
        return any(re.search(r"(?<![A-Za-z0-9])" + re.escape(a) + r"(?![A-Za-z0-9])", sentence, re.I) for a in aliases)

    _winner_phrase = re.compile(
        r"\b(selected|final|chosen|winning|winner|best|recommended)\b[^.]{0,60}\bmodel\b"
        r"|\bmodel\b[^.]{0,60}\b(selected|chosen|won)\b", re.I)
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if neg.search(sentence) or not _outcomes or not _tune_claim.search(sentence):
            continue
        for _name, _was_tuned in _outcomes.items():
            if not _was_tuned and _mentions(sentence, _name):
                return f"claims {_name} was hyperparameter-tuned"
        if best_model_name and _outcomes.get(str(best_model_name)) is False and _winner_phrase.search(sentence):
            return "claims the selected model was hyperparameter-tuned"
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if neg.search(sentence):
            continue
        for label, pattern, actually_true in checks:
            if pattern.search(sentence) and not actually_true:
                if label in _RESTATABLE_LABELS and ground_truth and pattern.search(ground_truth):
                    continue
                return label
    return None


def generate_pipeline_explanation(
    *,
    user_goal: str,
    preprocessing_plan: List[str],
    feature_plan: List[str],
    reduction_plan: List[str],
    best_model_name: str,
    decision_fields: Dict[str, Any],
    hard_corrections: Optional[List[Dict[str, Any]]] = None,
    soft_flags: Optional[List[Dict[str, Any]]] = None,
    dataset_studio_flags: Optional[List[Dict[str, Any]]] = None,
    fit_diagnosis_lines: Optional[List[str]] = None,
    goal_alignment_notes: Optional[List[Dict[str, Any]]] = None,
    target_column: Optional[str] = None,
    tuning_outcomes: Optional[List[Dict[str, Any]]] = None,
    run_facts: Optional[Dict[str, Any]] = None,
    methodology_notes: Optional[List[str]] = None,
    diagnostics_notes: Optional[List[str]] = None,
) -> tuple[str, Dict[str, Any]]:
    """
    Produces the "why THIS pipeline" explanation — preprocessing and
    feature-engineering choices, not the model pick (that's
    generate_model_comparison's job, which already does this for models).

    Same fall-back-safe pattern as generate_model_comparison: a
    deterministic explanation first (always correct, always available),
    then an optional LLM polish pass that explicitly ties choices back to
    the user's stated goal. If the goal is empty, or the LLM call fails,
    the deterministic version is returned unchanged — this can never make
    the pipeline explanation worse or less available than the old
    summarize_pipeline() output, only more informative when it works.

    hard_corrections/soft_flags/fit_diagnosis_lines/goal_alignment_notes are
    appended verbatim to whatever text is ultimately returned (deterministic
    path OR LLM polish path) — they're facts about the run, not narrative,
    so they're never left to the LLM's discretion to include, and the LLM
    prompt also gets them as ground truth so its prose doesn't contradict
    them. goal_alignment_notes specifically covers the case where the user
    manually picked a preprocessing setting that differs from what the
    supervisor decided independently — only the mismatches are rendered.

    Returns (explanation_text, meta) where meta is:
        {"attempted": bool, "used": bool, "latency_seconds": float|None,
         "tokens_total": int|None, "error": str|None}
    Previously this returned just the text and swallowed every LLM failure
    with a bare `except Exception: pass` — no way to tell "the goal was
    empty so nothing was attempted" apart from "the call was attempted and
    failed", and no cost/latency accounting at all for this LLM (unlike the
    supervisor and training-plan LLMs, which already track this). meta lets
    the caller (explain_pipeline_node in workflow.py) surface all of that on
    AutoMLState the same way, so this LLM's contribution can be ablated and
    failure-analyzed on its own terms instead of being invisible or lumped
    in with the supervisor LLM's decision-quality numbers.
    """
    meta: Dict[str, Any] = {
        "attempted": False, "used": False,
        "latency_seconds": None, "tokens_total": None, "error": None,
        "skipped": False,   # True only when AUTOML_SKIP_REPORT_LLM suppressed an otherwise-eligible call
    }
    lines = []
    if preprocessing_plan:
        lines.append("Preprocessing: " + ", ".join(preprocessing_plan))
    if feature_plan:
        lines.append("Feature engineering: " + ", ".join(feature_plan))
    if reduction_plan:
        lines.append("Dimensionality reduction: " + ", ".join(reduction_plan))
    lines.append(f"Selected model: {best_model_name}")
    if run_facts:
        lines.append(
            "Dataset facts: "
            f"{run_facts.get('numeric_features', '?')} numeric feature(s), "
            f"{run_facts.get('categorical_features', '?')} categorical feature(s), "
            f"{run_facts.get('missing_cells', '?')} missing cell(s)"
            + (" (so no categorical encoding or imputation was needed)"
               if run_facts.get("categorical_features") == 0 and not run_facts.get("missing_cells") else "")
        )
    if target_column:
        lines.append(f"Target column actually used: {target_column}")
    if tuning_outcomes:
        tuned = [str(t.get("name")) for t in tuning_outcomes if t.get("tuning_performed")]
        untuned = [
            f"{t.get('name')} ({t.get('tuning_skipped_reason') or 'not tuned'})"
            for t in tuning_outcomes if not t.get("tuning_performed")
        ]
        parts = []
        if tuned:
            parts.append("tuned: " + ", ".join(tuned))
        if untuned:
            parts.append("NOT tuned: " + ", ".join(untuned))
        lines.append("Hyperparameter tuning outcome per model - " + "; ".join(parts))

    # "hyperparameter_tuning" in decision_fields is the run-level SETTING (search allowed), not
    # an outcome. Passing it under that name made the writer say "tuning was applied" for runs
    # where the model was never tuned (clustering) or the search timed out. Rename it, and
    # state the real per-model outcome separately.
    decision_fields = dict(decision_fields or {})
    if "hyperparameter_tuning" in decision_fields:
        decision_fields["hyperparameter_tuning_enabled"] = decision_fields.pop("hyperparameter_tuning")
    notable = {
        k: v for k, v in decision_fields.items()
        if v not in (None, "", "none", "None") and str(v).strip().lower() != "false"
    }
    if notable:
        lines.append("Key decisions: " + ", ".join(f"{k}={v}" for k, v in notable.items()))

    heuristic_text = " | ".join(lines)

    always_block = "\n\n".join(filter(None, [
        _format_hard_corrections(hard_corrections),
        _format_methodology_notes(methodology_notes),
        _format_diagnostics_notes(diagnostics_notes),
        _format_soft_flags(soft_flags),
        _format_dataset_studio_flags(dataset_studio_flags),
        _format_fit_diagnoses(fit_diagnosis_lines),
        _format_goal_alignment_notes(goal_alignment_notes),
    ]))

    def _with_always_block(text: str) -> str:
        return f"{text}\n\n{always_block}" if always_block else text

    if not user_goal:
        # No stated goal to ground an explanation in — the deterministic
        # summary is already accurate, and an LLM pass here would just be
        # unfounded narrative with nothing to actually explain. attempted
        # stays False so this is never confused with a failed call.
        return _with_always_block(heuristic_text), meta

    from config import AUTOML_SKIP_REPORT_LLM  # local import, same reason as AUTOML_REPORT_TIMEOUT below
    if AUTOML_SKIP_REPORT_LLM:
        # Opt-in dev/dry-run switch. Same deterministic text as the failure path, no LLM call. user_goal is
        # untouched (it still reaches the supervisor/training LLMs); attempted stays False, skipped marks why.
        meta["skipped"] = True
        return _with_always_block(heuristic_text), meta

    meta["attempted"] = True
    t0 = time.time()

    # Same fast-fail pattern run_supervisor_decision() uses for the
    # supervisor LLM call: a bare llm.invoke() here had NO wall-clock
    # protection at all (build_report_llm() previously took no timeout
    # either), so a slow/hung call on AUTOML_REPORT_MODEL (a 550B model)
    # could only be stopped by the caller's own outer process kill — which
    # silently ate the rest of the time budget instead of falling back to
    # heuristic_text like every other LLM call in this pipeline does.
    # shutdown(wait=False) (not the `with ThreadPoolExecutor(...) as _pool:`
    # form) is deliberate: that context manager's __exit__ blocks until the
    # submitted thread finishes on its own, even after .result(timeout=...)
    # has already raised TimeoutError — Python threads can't be killed, so
    # that would silently turn "REPORT_LLM_TIMEOUT_SECONDS timeout" back
    # into "however long the real request actually took."
    from config import AUTOML_REPORT_TIMEOUT  # local import: avoid a hard
    # dependency on config.py for callers that stub build_report_llm() out

    REPORT_LLM_TIMEOUT_SECONDS = AUTOML_REPORT_TIMEOUT

    def _call_report_llm():
        from graph.supervisor import build_report_llm

        llm = build_report_llm(timeout=REPORT_LLM_TIMEOUT_SECONDS)
        ground_truth = heuristic_text + (f"\n{always_block}" if always_block else "")
        prompt = f"""You are an ML data scientist explaining a pipeline's preprocessing and
feature-engineering choices to a user.
User's stated goal: {user_goal}
Pipeline facts (ground truth — do not contradict or invent facts beyond these): {ground_truth}

Write a short (3-5 sentence) plain-English explanation of how these
preprocessing and feature-engineering choices relate to the user's stated
goal. Be specific about which decisions helped. If a decision seems to work
AGAINST the goal, say so honestly rather than forcing a fit — an honest
mismatch is more useful to the user than a false justification. If any
settings were auto-corrected or flagged (see the ground truth), mention
them plainly rather than glossing over them. If the methodology notes say the top models are
statistically tied, never call one a clear winner; say "importance", never "effect", for feature rankings.
Two accuracy rules: (1) The pipeline facts name the target column that was actually used.
If the user's goal is about a different quantity than that column, say so plainly instead of
writing as if the goal's wording were the target. (2) "hyperparameter_tuning_enabled" only says
the search was allowed; only claim a model was tuned if the tuning outcome line says it was; tuning is per model, so if the selected model is listed under NOT tuned, never say it was tuned. (3) If the scaling fact says scaling was applied only to some models, say exactly that; never describe scaling as applying to the whole pipeline.
Reply with ONLY the explanation text, no markdown, no preamble."""
        # NIM returns transient 503 "Service temporarily overloaded"; max_retries=0 on the client means one blip lost the
        # whole report polish (6/60 cells in the heart-disease run). Retry transient errors; the pool timeout still bounds it.
        _last_exc = None
        for _delay in (0, 3, 8):
            if _delay:
                time.sleep(_delay)
            try:
                return llm.invoke(prompt)
            except Exception as _exc:  # noqa: BLE001
                if not any(tok in str(_exc).lower() for tok in ("503", "502", "504", "overloaded", "temporarily")):
                    raise
                _last_exc = _exc
        raise _last_exc

    _pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        from graph.supervisor import _extract_token_usage

        future = _pool.submit(_call_report_llm)
        response = future.result(timeout=REPORT_LLM_TIMEOUT_SECONDS)
        meta["latency_seconds"] = time.time() - t0
        meta["tokens_total"] = _extract_token_usage(response).get("total_tokens")
        content = str(getattr(response, "content", response)).strip()
        if content:
            contradiction = _narrative_contradicts_facts(
                content,
                reduction_plan=reduction_plan,
                feature_plan=feature_plan,
                decision_fields=decision_fields,
                tuning_outcomes=tuning_outcomes,
                run_facts=run_facts,
                best_model_name=best_model_name,
                ground_truth=heuristic_text + (f"\n{always_block}" if always_block else ""),
            )
            if contradiction:
                meta["error"] = f"narrative rejected ({contradiction} that this run did not do); used deterministic text"
                return _with_always_block(heuristic_text), meta
            meta["used"] = True
            return _with_always_block(content), meta
        meta["error"] = "empty response content"
    except concurrent.futures.TimeoutError:
        meta["latency_seconds"] = REPORT_LLM_TIMEOUT_SECONDS
        meta["error"] = (
            f"TimeoutError: report LLM call did not return within "
            f"{REPORT_LLM_TIMEOUT_SECONDS}s"
        )
    except Exception as exc:  # noqa: BLE001 — a failed polish pass must not break the report
        meta["latency_seconds"] = time.time() - t0
        meta["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        _pool.shutdown(wait=False)

    return _with_always_block(heuristic_text), meta


def explain_manual_model_choice(
    *,
    task: str,
    profile: Dict[str, Any],
    target_column: Optional[str],
    user_goal: str,
    selected_models: List[str],
) -> List[Dict[str, Any]]:
    """
    Manual mode lets the user pick exact models to train (state.selected_models),
    with no requirement that the pick matches what the system would have
    suggested. This function is purely explanatory — it NEVER changes which
    models get trained — it just compares each manually-selected model
    against score_models_for_dataset()'s heuristic ranking for this
    dataset/task, so the report can say plainly whether the user's pick
    agrees with the system's own reasoning or conflicts with it, and why,
    either way (including the case where they agree, not just conflicts).

    Only covers tasks score_models_for_dataset() has a catalog for
    (binary/multiclass classification, regression) — returns [] otherwise,
    since there's nothing heuristic to compare against for other tasks.

    Returns one dict per selected model:
        {"model": <key>, "alignment": "matches" | "conflicts" | "unknown", "note": <str>}
    """
    if task not in MODEL_CATALOG or not selected_models:
        return []

    scored = score_models_for_dataset(task=task, profile=profile, target_column=target_column)
    if not scored:
        return []

    by_model = {row["model"]: row for row in scored}
    top = scored[0]  # already sorted (recommended desc, confidence desc)
    simplest = min(scored, key=lambda r: _INTERPRETABILITY_RANK.get(r["model"], 3))

    wants_simplicity = goal_requests_simplicity(user_goal)

    notes: List[Dict[str, Any]] = []
    for model_key in selected_models:
        row = by_model.get(model_key)

        if row is None:
            # Not every model in state.selected_models necessarily belongs to
            # this task's catalog (e.g. stale selection carried over from a
            # different task) — say so plainly rather than guessing.
            notes.append({
                "model": model_key,
                "alignment": "unknown",
                "note": (
                    f"'{model_key}' isn't in our heuristic catalog for "
                    f"{task.replace('_', ' ')}, so there's no dataset-driven "
                    "recommendation to compare it against. It will be trained as requested."
                ),
            })
            continue

        is_top_pick = model_key == top["model"]
        # A goal that emphasizes simplicity/interpretability can make a model
        # the wrong call even when it IS the raw top performance pick (e.g.
        # XGBoost being both the top heuristic scorer and "too complex" for a
        # stated simplicity goal) — so this is checked against the single
        # simplest model actually scored, not just against `top`, and takes
        # priority over a plain performance match below.
        simplicity_conflict = (
            wants_simplicity
            and model_key != simplest["model"]
            and _INTERPRETABILITY_RANK.get(model_key, 3) > _INTERPRETABILITY_RANK.get(simplest["model"], 3)
        )

        if simplicity_conflict:
            notes.append({
                "model": model_key,
                "alignment": "conflicts",
                "note": (
                    f"You selected {row['display_name']}, but your stated goal emphasized simplicity/"
                    f"interpretability, and {row['display_name']} is more complex than necessary for that. "
                    f"{simplest['display_name']} is the simplest model available for this task "
                    f"({simplest['reason']}). We trained {row['display_name']} as you requested."
                ),
            })
        elif is_top_pick:
            notes.append({
                "model": model_key,
                "alignment": "matches",
                "note": f"Your choice of {row['display_name']} matches what we'd have recommended for this dataset: {row['reason']}",
            })
        elif row["recommended"]:
            notes.append({
                "model": model_key,
                "alignment": "matches",
                "note": (
                    f"{row['display_name']} is one of our recommended models for this dataset "
                    f"({row['reason']}), though {top['display_name']} scored slightly higher on our "
                    f"heuristics ({top['reason']})."
                ),
            })
        else:
            notes.append({
                "model": model_key,
                "alignment": "conflicts",
                "note": (
                    f"You selected {row['display_name']}, but our heuristics would have recommended "
                    f"{top['display_name']} instead ({top['reason']}). Our concern with "
                    f"{row['display_name']}: {row['reason']}. We trained {row['display_name']} as you requested."
                ),
            })

    return notes


def explain_metrics_plan(
    *,
    task: str,
    metrics_plan: List[str],
    df: Any,
    target_column: Optional[str],
) -> str:
    """
    Dataset-grounded 'why these metrics' explanation — e.g. class-balance
    rationale for accuracy vs. F1. Deterministic, no LLM call: the metric
    space is small and rule-based, so this is cheaper and more auditable
    than an LLM guess, and it can never drift from what
    compute_supervised_metrics() actually computes.
    """
    if not metrics_plan:
        return ""

    is_classification = task in {"binary_classification", "multiclass_classification", "multilabel_classification"}
    is_regression = task in {"regression", "multioutput_regression"}
    parts: List[str] = []

    if is_classification and target_column is not None and target_column in getattr(df, "columns", []):
        try:
            counts = df[target_column].value_counts(normalize=True)
            n_classes = len(counts)
            majority_share = float(counts.iloc[0]) if n_classes else 0.0
            minority_share = float(counts.iloc[-1]) if n_classes else 0.0
            imbalance_ratio = (majority_share / minority_share) if minority_share > 0 else float("inf")
            balanced = n_classes > 0 and majority_share < 0.60 and imbalance_ratio < 2.0
        except Exception:
            majority_share, imbalance_ratio, balanced = 0.0, 1.0, True

        if "accuracy" in metrics_plan:
            if balanced:
                parts.append(f"Accuracy selected because classes are reasonably balanced (largest class is {majority_share:.0%} of rows).")
            else:
                parts.append(
                    f"Accuracy included, but interpret it cautiously — the largest class makes up "
                    f"{majority_share:.0%} of rows, so a model that just predicted that class every time "
                    f"would still score high on accuracy alone."
                )

        f1_key = next((k for k in ("f1_macro", "f1_micro", "f1") if k in metrics_plan), None)
        if f1_key:
            label = _format_label(f1_key)
            if balanced:
                parts.append(f"{label} included alongside accuracy as a cross-check, even though classes are fairly even here.")
            else:
                parts.append(
                    f"{label} included because class frequencies differ (roughly {imbalance_ratio:.1f}x between "
                    f"the largest and smallest class) — it weighs each class instead of being dominated by the "
                    f"majority class the way accuracy can be."
                )

        if not f1_key and "precision" in metrics_plan and "recall" in metrics_plan:
            parts.append("Precision and Recall included separately so you can see the false-positive/false-negative trade-off directly, rather than only their combined F1 score.")
        elif not f1_key and "precision" in metrics_plan:
            parts.append("Precision included to track how often positive predictions are actually correct.")
        elif not f1_key and "recall" in metrics_plan:
            parts.append("Recall included to track how many actual positive cases the model catches — relevant when missing one is costly.")

        if "roc_auc" in metrics_plan:
            parts.append("ROC AUC included to summarize ranking quality across all classification thresholds, not just the default 0.5 cutoff.")

    elif is_regression:
        if "r2" in metrics_plan:
            parts.append("R² included to show what share of the target's variance the model explains (1.0 = perfect, 0.0 = no better than predicting the mean).")
        if "rmse" in metrics_plan:
            parts.append("RMSE included in the same units as the target, and penalizes large errors more heavily than small ones.")
        if "mae" in metrics_plan:
            parts.append("MAE included as an outlier-robust companion to RMSE — errors aren't squared, so one bad prediction won't dominate the score.")
        if "mse" in metrics_plan and "rmse" not in metrics_plan:
            parts.append("MSE included to penalize large errors heavily, though it's in squared target units — see RMSE for the same idea in the target's actual units.")

    if not parts:
        return f"Tracking: {', '.join(_format_label(m) for m in metrics_plan)}."

    return " ".join(parts)
    
def build_per_model_explanations(
    *,
    leaderboard: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Attaches 'explanation', 'strengths', 'weaknesses', and 'tuning_note' to
    EVERY row in the leaderboard (not just the winner), using the real
    metric values from this run. Mutates and returns the same list, so it's
    safe to call as `state["leaderboard"] = build_per_model_explanations(...)`.
    """
    if not leaderboard:
        return leaderboard

    ranked = _rank_leaderboard(leaderboard)
    winner = ranked[0]
    winner_score = winner.get("primary_score")
    winner_metric = winner.get("primary_metric", "score")

    for idx, row in enumerate(ranked):
        name = row.get("name", "this model")
        metric = row.get("primary_metric", winner_metric)
        score = row.get("primary_score")
        pretty_metric = _format_label(metric)

        if idx == 0:
            runner_up = ranked[1] if len(ranked) > 1 else None
            if runner_up and isinstance(score, (int, float)) and isinstance(runner_up.get("primary_score"), (int, float)):
                diff = abs(score - runner_up["primary_score"])
                close_call = diff <= max(abs(score) * 0.05, 1e-6)
                if close_call:
                    w_rank = _INTERPRETABILITY_RANK.get(str(name), None)
                    r_rank = _INTERPRETABILITY_RANK.get(str(runner_up.get("name")), None)
                    if w_rank is not None and r_rank is not None and w_rank > r_rank:
                        # Winner is the MORE complex model: the old canned line ("doesn't need a
                        # more complex model") contradicted the result. Say what the tie means.
                        tail = (
                            f"the simpler {runner_up.get('name')} is effectively tied, so the extra "
                            "complexity of the winner is not clearly earning its keep."
                        )
                    elif w_rank is not None and r_rank is not None and w_rank < r_rank:
                        tail = "so the simpler model is enough here; the more complex runner-up adds nothing measurable."
                    else:
                        tail = "so the two are effectively tied on this metric."
                    explanation = (
                        f"Achieved the best {pretty_metric} ({score:.4f}) among all evaluated models. "
                        f"{runner_up.get('name')} performed nearly identically (difference {_gap_phrase(score, runner_up['primary_score'])}), {tail}"
                    )
                else:
                    explanation = (
                        f"Achieved the best {pretty_metric} ({score:.4f}) among all evaluated models, "
                        f"{_gap_phrase(score, runner_up['primary_score'])} ahead of the next-best model ({runner_up.get('name')})."
                    )
            else:
                explanation = f"Achieved the best {pretty_metric} ({score:.4f}) among all evaluated models." \
                    if isinstance(score, (int, float)) else f"Selected as the best model on {pretty_metric}."
        else:
            if isinstance(score, (int, float)) and isinstance(winner_score, (int, float)):
                gap = abs(winner_score - score)
                explanation = f"Ranked #{idx + 1} — {_gap_phrase(winner_score, score)} behind {winner.get('name')} on {pretty_metric}."
            else:
                explanation = f"Ranked #{idx + 1} on {pretty_metric}."

        sw = _sw_lookup(name)
        row["explanation"] = explanation
        row["strengths"] = sw["strengths"]
        row["weaknesses"] = sw["weaknesses"]
        row["tuning_note"] = _tuning_note(row, ranked)

    return ranked

# ── Reliability / Confidence scoring ──────────────────────────────────────
# Fully deterministic 0-100 score for the model actually being surfaced to
# the user (recommended_candidate in workflow.py, which may differ from the
# pure primary-metric winner on a goal-aligned run). Built entirely from
# numbers this run already produced elsewhere: cross-validation stability
# (or a train/test generalization gap as a fallback), the margin over the
# runner-up on the primary metric, dataset quality (missing values,
# duplicates, sample size), and how much special-case preprocessing the
# pipeline needed. Nothing here is LLM-narrated — every component carries a
# `detail` string built from a real number, so the score can never claim
# more confidence than the run actually earned.

RELIABILITY_WEIGHTS: Dict[str, float] = {
    "cv_stability": 0.35,
    "margin_over_runner_up": 0.25,
    "data_quality": 0.25,
    "preprocessing_simplicity": 0.15,
}

# CV coefficient-of-variation (std / |mean|) at or above this is treated as
# "unstable" (component score floors at 0); at 0 CoV the component scores 1.
CV_INSTABILITY_CEILING = 0.15

# Same idea for the train/test gap fallback (used when a candidate has no
# transparency CV pass) — expressed in the metric's own units, same scale
# as OVERFIT_GAP_THRESHOLD in workflow.py.
FIT_GAP_CEILING = 0.10

# Primary-metric margin over the runner-up (as a % of the winner's own
# score) at or above this is treated as a "decisive" win (component score
# caps at 1); below it, the score scales down linearly to 0 at a dead heat.
DECISIVE_MARGIN_PCT = 5.0

# Silhouette below this is conventionally read as weak/no cluster structure; a clustering
# winner under it cannot be labelled better than Low reliability.
SILHOUETTE_WEAK_STRUCTURE = 0.25


def _cv_stability_component(winner: Dict[str, Any]) -> Dict[str, Any]:
    metrics = winner.get("metrics") or {}
    cv_mean = metrics.get("cv_mean_score")
    cv_std = metrics.get("cv_std_score")
    if isinstance(cv_mean, (int, float)) and isinstance(cv_std, (int, float)) and cv_mean:
        cov = abs(cv_std / cv_mean)
        score = max(0.0, 1.0 - min(cov / CV_INSTABILITY_CEILING, 1.0))
        detail = (
            f"Cross-validated score varied {cov * 100:.1f}% across folds "
            f"(mean {cv_mean:.4f}, std {cv_std:.4f})."
        )
        return {"score": round(score, 3), "detail": detail}

    # No transparency CV pass for this candidate (skipped for cost reasons,
    # or the run used a plain train_test_split) — fall back to the
    # train/test generalization gap captured in fit_diagnostics, if any.
    fit_diag = winner.get("fit_diagnostics") or {}
    gap = fit_diag.get("gap")
    if isinstance(gap, (int, float)):
        score = max(0.0, 1.0 - min(abs(gap) / FIT_GAP_CEILING, 1.0))
        detail = f"No extra cross-validation pass ran for this model; train/test gap on the primary metric was {gap:.4f}."
        return {"score": round(score, 3), "detail": detail}

    return {
        "score": 0.6,
        "detail": "No cross-validation variance or train/test gap was available for this model — scored neutral.",
    }


def _margin_component(winner: Dict[str, Any], ranked: List[Dict[str, Any]]) -> Dict[str, Any]:
    names_in_order = [row.get("name") for row in ranked]
    runner_up = None
    for row in ranked:
        if row.get("name") != winner.get("name"):
            runner_up = row
            break

    winner_score = winner.get("primary_score")
    if not runner_up or not isinstance(winner_score, (int, float)) or not winner_score:
        return {
            "score": 0.6,
            "detail": "Only one model trained successfully this run, so there's no runner-up to compare margin against — scored neutral.",
        }
    runner_score = runner_up.get("primary_score")
    if not isinstance(runner_score, (int, float)):
        return {"score": 0.6, "detail": "Runner-up score unavailable — scored neutral."}

    leader = ranked[0] if ranked else None
    if leader and leader.get("name") != winner.get("name") and isinstance(leader.get("primary_score"), (int, float)):
        # The scored model is NOT the raw-metric leader (e.g. picked for goal fit): it trails.
        pct = abs(leader["primary_score"] - winner_score) / max(abs(leader["primary_score"]), 1e-12) * 100
        score = max(0.0, 0.5 - 0.5 * min(pct / DECISIVE_MARGIN_PCT, 1.0))
        detail = (
            f"Trails the top-ranked model ({leader.get('name')}) by {pct:.1f}% (relative) on "
            f"{winner.get('primary_metric', 'score')}; selected for goal fit, not raw score."
        )
        return {"score": round(score, 3), "detail": detail}

    pct = abs(winner_score - runner_score) / abs(winner_score) * 100
    score = min(pct / DECISIVE_MARGIN_PCT, 1.0)
    detail = (
        f"Beat the next-best model ({runner_up.get('name')}) by {pct:.1f}% (relative) on "
        f"{winner.get('primary_metric', 'score')}."
    )
    return {"score": round(score, 3), "detail": detail}


def _data_quality_component(dataset_profile: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    profile = dataset_profile or {}
    row_count = int(profile.get("row_count", 0) or 0)
    missing_cells = int(profile.get("missing_cells", 0) or 0)
    col_count = int(profile.get("column_count", 1) or 1)
    duplicate_rows = int(profile.get("duplicate_rows", 0) or 0)

    missing_pct = missing_cells / max(1, row_count * col_count) * 100
    duplicate_pct = duplicate_rows / max(1, row_count) * 100

    penalty = 0.0
    notes: List[str] = []
    if missing_pct > 0:
        penalty += min(missing_pct / 20.0, 0.4)
        notes.append(f"{missing_pct:.1f}% missing cells")
    if duplicate_pct > 0:
        penalty += min(duplicate_pct / 20.0, 0.3)
        notes.append(f"{duplicate_pct:.1f}% duplicate rows")
    if 0 < row_count < 200:
        penalty += 0.3
        notes.append(f"only {row_count} rows")

    score = max(0.0, 1.0 - penalty)
    detail = (
        "Clean dataset going into training — no missing values, duplicates, or small-sample concerns."
        if not notes else
        "Data quality concerns detected before training: " + ", ".join(notes) + "."
    )
    return {"score": round(score, 3), "detail": detail}


def _preprocessing_simplicity_component(preprocessing_signals: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    signals = preprocessing_signals or {}
    interventions: List[str] = []
    if signals.get("has_missing"):
        interventions.append("missing-value imputation")
    if (signals.get("duplicates_removed") or 0) > 0:
        interventions.append("duplicate-row removal")
    if signals.get("outlier_strategy") not in (None, "none"):
        interventions.append("outlier handling")
    if signals.get("imbalance_handling") not in (None, "none"):
        interventions.append("class-imbalance correction")
    if (signals.get("feature_selection_plan") or {}).get("enabled"):
        interventions.append("feature selection")
    if (signals.get("polynomial_features") or {}).get("enabled"):
        interventions.append("polynomial feature expansion")

    penalty = min(len(interventions) * 0.15, 0.75)
    score = max(0.0, 1.0 - penalty)
    detail = (
        "No special-case preprocessing was required — the pipeline ran on defaults."
        if not interventions else
        f"Required {len(interventions)} preprocessing intervention(s): {', '.join(interventions)}."
    )
    return {"score": round(score, 3), "detail": detail}


def compute_reliability_score(
    *,
    task: str,
    ranked: List[Dict[str, Any]],
    winner: Optional[Dict[str, Any]],
    dataset_profile: Optional[Dict[str, Any]] = None,
    preprocessing_signals: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Deterministic 0-100 reliability/confidence score for `winner` (a
    leaderboard row), combining four already-computed signals:
      - cross-validation stability, or the train/test gap as a fallback
        when no CV pass ran for this candidate
      - margin over the runner-up on the primary metric
      - dataset quality (missing values, duplicates, sample size)
      - how much special-case preprocessing the pipeline needed

    Returns {"score": int|None, "label": "High"|"Medium"|"Low"|"Unknown",
    "components": {...}, "reasons": [...]}. `reasons` is the flat list of
    per-component `detail` strings, ready to render as-is (this is the
    "Confidence Score + Reason" list from the design doc).
    """
    if not winner:
        return {
            "score": None,
            "label": "Unknown",
            "components": {},
            "reasons": ["No trained model was available to score."],
        }

    raw_components = {
        "cv_stability": _cv_stability_component(winner),
        "margin_over_runner_up": _margin_component(winner, ranked or [winner]),
        "data_quality": _data_quality_component(dataset_profile),
        "preprocessing_simplicity": _preprocessing_simplicity_component(preprocessing_signals),
    }

    weighted = sum(
        raw_components[key]["score"] * weight
        for key, weight in RELIABILITY_WEIGHTS.items()
    )
    score_pct = round(weighted * 100)

    caps: List[str] = []
    fit_diag = (winner.get("fit_diagnostics") or {})
    if fit_diag.get("overfitting_detected"):
        score_pct = min(score_pct, 74)
        caps.append("Capped at Medium: the winner was flagged as overfitting (train score far better than test).")
    primary_metric = str(winner.get("primary_metric") or "")
    primary_score = winner.get("primary_score")
    if task == "clustering" and primary_metric == "silhouette_score" and isinstance(primary_score, (int, float)):
        if primary_score < SILHOUETTE_WEAK_STRUCTURE:
            score_pct = min(score_pct, 54)
            caps.append(
                f"Capped at Low: silhouette {primary_score:.3f} is below {SILHOUETTE_WEAK_STRUCTURE} - "
                "the clusters are only weakly separated."
            )

    if score_pct >= 80:
        label = "High"
    elif score_pct >= 55:
        label = "Medium"
    else:
        label = "Low"

    return {
        "model": winner.get("name"),
        "score": score_pct,
        "label": label,
        "components": {
            key: {
                "score": raw_components[key]["score"],
                "weight": RELIABILITY_WEIGHTS[key],
                "detail": raw_components[key]["detail"],
            }
            for key in RELIABILITY_WEIGHTS
        },
        "reasons": [raw_components[key]["detail"] for key in RELIABILITY_WEIGHTS] + caps,
    }