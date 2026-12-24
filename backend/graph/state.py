from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict

import pandas as pd


class AutoMLState(TypedDict, total=False):
    run_id: str
    original_filename: str
    input_path: str

    mode: str
    manual_task: Optional[str]
    user_goal: str
    target_column_hint: Optional[str]
    time_column_hint: Optional[str]

    dataframe: pd.DataFrame
    feature_columns: List[str]
    target_column: Optional[str]
    # How target_column above was actually resolved — see resolve_target_column()
    # in workflow.py. One of "none", "user_hint", "supervisor", "name_hint",
    # "last_column_guess", or "supervisor_last_resort_guess" (the supervisor's
    # own decision came from a last-resort guess with no real hint/goal/LLM
    # signal — see target_detection_method in supervisor.py). The last two
    # values mean target_column is a best-effort guess worth double-checking,
    # not a confident detection.
    target_resolution_method: Optional[str]
    time_column: Optional[str]

    raw_schema: Dict[str, Any]
    dropped_features: List[str]
    dataset_profile: Dict[str, Any]
    original_profile: Dict[str, Any]
    sample_rows: List[Dict[str, Any]]

    supervisor_decision: Dict[str, Any]
    selected_task: str
    # "true"/"false": whether AUTOML_V2_GUARDS was on for this run (set in infer_task_type_node).
    v2_guards: str
    # Outcome of maybe_oversample(): False when oversampling was requested but skipped or failed.
    oversample_applied: Optional[bool]
    oversample_skip_reason: Optional[str]
    preprocessing_plan: List[str]
    feature_engineering_plan: List[str]
    dimensionality_reduction_plan: List[str]
    model_families: List[str]
    metrics_plan: List[str]

    # Explicit, model-name-level selection made by the user in Manual mode
    # (e.g. ["random_forest", "xgboost"]). Empty/None means "train every
    # model in the chosen model_families", preserving today's Auto behaviour.
    selected_models: Optional[List[str]]
    model_recommendations: List[Dict[str, Any]]
    model_comparison_explanation: str
    metrics_rationale: str
    decision_trace: List[Dict[str, Any]]

    # Fine-grained preprocessing/training strategy decided by the supervisor
    # (and, for training-specific fields, the dedicated training-plan LLM).
    missing_value_strategy: Dict[str, str]
    duplicate_handling: str
    # Ground-truth counts from preprocess_data_node — duplicates_found is the
    # raw count before any handling, duplicates_removed is what was actually
    # dropped (0 if duplicate_handling == "keep", or if there were none to
    # begin with). Reports should quote these, not just duplicate_handling,
    # which only names the strategy and says nothing about what happened.
    duplicates_found: int
    duplicates_removed: int
    outlier_strategy: str
    encoding_type: str
    scaling_method: str
    normalization: bool
    imbalance_handling: str
    feature_interactions: bool
    polynomial_features: Dict[str, Any]
    feature_selection_plan: Dict[str, Any]
    cross_validation_strategy: str
    cv_folds: int
    cv_repeats: int
    n_target_rows_dropped: int
    class_weight_coverage: Dict[str, List[str]]
    data_diagnostics: Dict[str, Any]
    n_rows_before_target_filter: int
    feature_selection_effective: str
    per_family_encoding: bool
    encoding_by_family: Dict[str, str]
    enable_target_log_transform: bool
    target_transform: str
    target_skew_train: Optional[float]
    paired_comparison: Optional[Dict[str, Any]]

    # Whether to run a budget-aware RandomizedSearchCV per candidate model
    # (see workflow.tuning_plan). Defaults to True; set False to fall back
    # to the old fixed-hyperparameter behaviour for a faster/simpler run.
    enable_hyperparameter_tuning: bool

    # Audit trail (patch): the sklearn scorer the tuning search actually
    # optimised. Can differ from PRIMARY_METRIC_BY_TASK (a static per-task default).
    tuning_scoring_used: Optional[str]

    # ── Ablation / cost-accounting instrumentation ───────────────────────────
    # Controls how infer_task_type_node produces the supervisor decision:
    #   "llm"           -> normal behaviour (supervisor LLM + training-plan LLM)
    #   "deterministic" -> skip both LLM calls, use _deterministic_fallback_decision only
    #   "random"        -> skip both LLM calls, use a randomized-but-valid config
    # Used by control_experiment.py's ablation matrix to isolate what the LLM
    # is actually contributing vs. the heuristic fallback or pure randomness.
    decision_mode: str
    # Seed for decision_mode="random" (RANDOM_STATE + repeat_idx in control_experiment.py) so random-baseline repeats are reproducible.
    random_seed: Optional[int]

    # Optional NVIDIA NIM model id override for the supervisor LLM call,
    # forwarded to run_supervisor_decision(supervisor_model=...) in
    # infer_task_type_node. None (default) means "use AUTOML_SUPERVISOR_MODEL
    # from config.py", i.e. today's behaviour is unchanged. Set this to run
    # the identical decision pipeline through a second model — see
    # AUTOML_SUPERVISOR_MODEL_ALT in config.py and --supervisor-models in
    # control_experiment.py's cross-model generalization ablation. Ignored
    # when decision_mode is "deterministic"/"random" (no model call happens).
    supervisor_model_override: Optional[str]

    # Populated by infer_task_type_node from the supervisor_decision so that
    # downstream consumers (control_experiment.py) don't have to reach into
    # the nested decision dict.
    decision_mode_used: Optional[str]
    # Which model id was actually requested for this run's supervisor call
    # (None for decision_mode "deterministic"/"random"). Distinct from
    # decision_mode_used: this tells you WHICH llm, not whether an llm ran.
    supervisor_model_used: Optional[str]
    supervisor_llm_latency_seconds: Optional[float]
    supervisor_llm_tokens_total: Optional[int]
    # None when decision_mode="llm" succeeded (or when decision_mode was
    # "deterministic"/"random" on purpose). Otherwise the exception type +
    # message from the failed supervisor LLM call — see run_supervisor_decision()
    # in supervisor.py. Lets you tell "the LLM chose the same thing the
    # fallback would've" apart from "the LLM call never actually happened."
    supervisor_llm_error: Optional[str]
    training_llm_latency_seconds: Optional[float]
    training_llm_tokens_total: Optional[int]
    # Same semantics as supervisor_llm_error, for the dedicated training-plan
    # LLM (_run_training_plan_llm() in supervisor.py). Previously this call's
    # exceptions were silently swallowed (bare `except Exception: return
    # None, ...`) so a failure was indistinguishable from "the LLM agreed
    # with the fallback" — both looked like training_plan_source="fallback"
    # with no further explanation. None means the call succeeded (or wasn't
    # attempted because decision_mode wasn't "llm").
    training_llm_error: Optional[str]

    # ── Report-writing LLM instrumentation (generate_pipeline_explanation) ──
    # Kept as its own fields, separate from supervisor_llm_*/training_llm_*
    # above, because they answer a different question: those two measure
    # DECISION quality (did the LLM pick a good pipeline?), this one measures
    # EXPLANATION quality (did the LLM produce a good write-up of a decision
    # that was already made?). Conflating them under one "LLM contribution"
    # number would hide that a run can have a perfect decision LLM and a
    # failed report LLM, or vice versa. report_llm_attempted is False (and
    # every other field here is None) whenever user_goal is empty, since
    # generate_pipeline_explanation() intentionally skips the LLM call in
    # that case rather than treating it as a failure.
    report_llm_attempted: Optional[bool]
    # True only if the LLM call returned usable non-empty content that was
    # actually used in pipeline_explanation. False means either the call
    # wasn't attempted, or it was attempted and the deterministic fallback
    # text was used instead (see report_llm_error for why).
    report_llm_used: bool
    report_llm_latency_seconds: Optional[float]
    report_llm_tokens_total: Optional[int]
    # None when not attempted, or attempted and succeeded. Otherwise the
    # exception type + message from the failed report LLM call — see
    # generate_pipeline_explanation() in model_recommender.py.
    report_llm_error: Optional[str]
    # True when AUTOML_SKIP_REPORT_LLM suppressed the report LLM call (attempted is then False). Distinguishes
    # "skipped on purpose" from "no user_goal" - both leave report_llm_attempted False.
    report_llm_skipped: Optional[bool]
    # Wall-clock seconds per graph node, e.g. {"ingest_data": 0.41, "train_candidate_models": 83.2, ...}.
    # Written by the _timed_node wrapper in build_graph(); a node that did not run is simply absent.
    node_timings_seconds: Optional[Dict[str, float]]

    # ── Preprocessing correction/advisory trail ───────────────────────────
    # Two tiers, kept strictly separate — see _apply_hard_corrections() and
    # _apply_soft_flags() in workflow.py:
    #
    # hard_corrections: objectively-broken decision/model-family combinations
    # that were silently going to hurt or break the run (e.g. scaling_method
    # "none" paired with a distance/kernel-based model family, or a k-fold
    # count that isn't a valid k-fold count). These ARE auto-fixed — the
    # field's value in state is the corrected one — and every fix is logged
    # here as {"field", "was", "now", "reason"} so the report can say plainly
    # what changed and why, instead of silently overriding.
    #
    # soft_flags: genuine judgment calls (mean vs median, keeping duplicate
    # rows, skipping outlier handling, etc.) that a reasonable person could
    # go either way on, and where the user/supervisor's choice might reflect
    # domain knowledge this pipeline doesn't have. These are NEVER changed —
    # only surfaced as {"field", "value", "note"} advisory notes so the
    # report can educate without overruling.
    hard_corrections: List[Dict[str, Any]]
    soft_flags: List[Dict[str, Any]]

    # ── User manual preprocessing intent (comparison-only, never authoritative) ─
    # What the user explicitly picked for preprocessing (e.g. via a manual-mode
    # form), if anything, BEFORE the supervisor made its own independent
    # decision. No decision-making node in this graph reads this field — the
    # supervisor's own choice (missing_value_strategy, scaling_method,
    # outlier_strategy, imbalance_handling, etc.) always drives the actual
    # run. Kept only so the report can compare "what you asked for" vs "what
    # we did instead, and why." Keys should match state field names, using
    # "." for nested fields (e.g. "missing_value_strategy.numeric").
    user_preprocessing_overrides: Dict[str, Any]

    # Educational diff between user_preprocessing_overrides and the
    # supervisor's final choice for the same field, evaluated against
    # user_goal. Purely informational, never corrective — see
    # _apply_goal_alignment_review() in workflow.py. Entries:
    # {"field", "user_chose", "model_chose", "aligned": bool, "note"}
    goal_alignment_notes: List[Dict[str, Any]]
    goal_task_mismatch: Optional[str]

    # ── Dataset Studio pre-training edits ─────────────────────────────────
    # /api/edit-dataset operations already baked into the saved file BEFORE
    # this run starts (raw file editor — no concept of task/target/goal).
    # dataset_studio_operations: structured op list as sent by the frontend,
    # e.g. [{"op": "impute_mean", "col": "age"}, ...].
    # dataset_studio_ops_log: the human-readable log the server/frontend
    # already produced for the same ops, kept for display purposes.
    # dataset_studio_reconciliation: facts (never corrections — the edits
    # are already irreversible) produced once target_column/dropped_features/
    # scaling_method are known. See _reconcile_dataset_studio_operations()
    # in workflow.py. Each entry: {"kind": "dead_effect"|"redundancy"|
    # "goal_relevance", "op": <op name>, "col": <column>, "note": <str>}.
    dataset_studio_operations: List[Dict[str, Any]]
    dataset_studio_ops_log: List[str]
    dataset_studio_reconciliation: List[Dict[str, Any]]

    trained_candidates: List[Dict[str, Any]]
    rejected_candidates: List[Dict[str, Any]]
    leaderboard: List[Dict[str, Any]]
    best_candidate: Dict[str, Any]
    # Goal-aware second pick alongside best_candidate. best_candidate is
    # ALWAYS the pure primary-metric winner (candidate_sort_key in
    # workflow.py) and never changes. recommended_candidate is the same
    # model UNLESS the stated user_goal names a preference (currently:
    # simplicity/interpretability) this run's ranking metric doesn't
    # capture, and a goal-aligned alternative is within
    # model_recommender.GOAL_GAP_THRESHOLD_PCT of the winner on that
    # metric — in which case the alternative is promoted here instead.
    # See model_recommender.resolve_recommended_candidate / _goal_tradeoff_note.
    recommended_candidate: Dict[str, Any]
    # The ONE model the report presents as the answer (= recommended_candidate's name).
    # best_candidate stays the pure primary-metric winner; the UI should show a single
    # "Final model" badge from this field, with final_model_reason as the one-line why.
    final_model_name: str
    final_model_reason: str
    # Deterministic 0-100 reliability/confidence score for recommended_candidate
    # — see compute_reliability_score() in model_recommender.py. Shape:
    # {"score": int, "label": "High"|"Medium"|"Low", "components": {...}, "reasons": [...]}
    reliability_report: Dict[str, Any]
    # Heuristic "Potential data leakage & limitations" report - see
    # build_leakage_and_limitations() in model_recommender.py. Shape:
    # {"summary": str, "findings": [{"severity","kind","title","detail","columns"}],
    #  "limitations": [str], "checks_run": [str]}. Advisory only, never changes the run.
    leakage_report: Dict[str, Any]
    pipeline_explanation: str

    artifact_dir: str
    artifact_bundle_path: str
    artifact_metadata_path: str

    prediction_input: Any
    prediction_output: Any

    warnings: List[str]
    errors: List[str]
    workflow_path: List[str]


def make_initial_state(
    *,
    run_id: str,
    input_path: str,
    original_filename: str,
    mode: str = "auto",
    manual_task: Optional[str] = None,
    user_goal: str = "",
    target_column_hint: Optional[str] = None,
    time_column_hint: Optional[str] = None,
    artifact_dir: str = "",
    selected_models: Optional[List[str]] = None,
    model_recommendations: Optional[List[Dict[str, Any]]] = None,
    enable_hyperparameter_tuning: bool = True,
    decision_mode: str = "llm",
    supervisor_model_override: Optional[str] = None,
    random_seed: Optional[int] = None,
    dataset_studio_operations: Optional[List[Dict[str, Any]]] = None,
    dataset_studio_ops_log: Optional[List[str]] = None,
    user_preprocessing_overrides: Optional[Dict[str, Any]] = None,
) -> AutoMLState:
    return AutoMLState(
        run_id=run_id,
        input_path=input_path,
        original_filename=original_filename,
        mode=mode,
        manual_task=manual_task,
        user_goal=user_goal,
        target_column_hint=target_column_hint,
        time_column_hint=time_column_hint,
        warnings=[],
        errors=[],
        workflow_path=[],
        artifact_dir=artifact_dir,
        trained_candidates=[],
        rejected_candidates=[],
        leaderboard=[],
        hard_corrections=[],
        soft_flags=[],
        user_preprocessing_overrides=user_preprocessing_overrides or {},
        goal_alignment_notes=[],
        selected_models=[str(m).strip() for m in (selected_models or []) if str(m).strip()],
        model_recommendations=model_recommendations or [],
        model_comparison_explanation="",
        enable_hyperparameter_tuning=enable_hyperparameter_tuning,
        decision_mode=decision_mode,
        supervisor_model_override=supervisor_model_override,
        random_seed=random_seed,
        dataset_studio_operations=dataset_studio_operations or [],
        dataset_studio_ops_log=dataset_studio_ops_log or [],
        dataset_studio_reconciliation=[],
    )