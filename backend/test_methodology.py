"""
test_methodology.py - executable evidence for the paper's methodology claims (one file, no other additions).

Run from the backend/ folder:   python -m pytest test_methodology.py -v

  Claim                                              Test
  -------------------------------------------------  ----------------------------------------------
  duplicates never cross the train/test barrier      test_group_aware_split_keeps_duplicates_together
  oversampling is fit inside training folds only     test_fold_oversampling_*  (structure + empirical)
  two-tier leakage guard (data-driven tier)          test_leakage_guard_*
  LLM output cannot crash execution                  test_log_target_*  /  test_deterministic_fallback_*
  workflow <-> ground_truth helper parity            test_helper_parity_with_ground_truth
"""
from __future__ import annotations

import ast
import inspect
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

workflow = pytest.importorskip("graph.workflow", reason="run from backend/ with the project's dependencies installed")
gt = pytest.importorskip("ground_truth")

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------------------------------------------
# Tier 3 - splitting and fold isolation
# ---------------------------------------------------------------------------------------------------------------
def test_group_aware_split_keeps_duplicates_together():
    rng = np.random.RandomState(0)
    base = pd.DataFrame({"a": rng.randint(0, 6, 300), "b": rng.randint(0, 6, 300)})
    y = pd.Series(rng.randint(0, 2, 300))
    X_tr, X_te, _, _ = workflow.group_aware_train_test_split(base, y, test_size=0.2, random_state=42, stratify=True)
    train_rows = set(map(tuple, X_tr.to_numpy()))
    test_rows = set(map(tuple, X_te.to_numpy()))
    assert not (train_rows & test_rows), "identical feature vectors appear on both sides of the split"


def _imbalanced(n=400, minority=0.1, seed=0):
    rng = np.random.RandomState(seed)
    y = pd.Series((rng.rand(n) < minority).astype(int))
    X = pd.DataFrame(rng.randn(n, 6), columns=list("abcdef"))   # features carry NO signal
    return X, y


def test_fold_oversampling_never_touches_validation_folds():
    X, y = _imbalanced()
    splits = workflow._oversampled_fold_splits(5, X, y, random_state=42)
    assert len(splits) == 5
    for train_idx, test_idx in splits:
        assert not (set(test_idx) & set(train_idx)), "a validation row leaked into its own training fold"
        assert len(set(test_idx)) == len(test_idx), "validation fold contains duplicated rows"
        counts = np.bincount(y.to_numpy()[train_idx])
        assert counts[0] == counts[1], "training fold was not balanced"


def test_fold_oversampling_does_not_inflate_cv_score():
    """Empirical version of the leakage claim: on pure-noise features a memorising model must score ~chance.
    Oversampling BEFORE cv lets minority copies sit in both folds, so 1-NN looks far better than chance."""
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    from sklearn.neighbors import KNeighborsClassifier

    X, y = _imbalanced(n=600, minority=0.1, seed=1)
    knn = KNeighborsClassifier(n_neighbors=1)

    X_pre, y_pre = workflow.maybe_oversample(X, y, "oversample")          # the OLD, leaky order
    leaky = cross_val_score(knn, X_pre, y_pre, scoring="balanced_accuracy",
                            cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()

    safe = cross_val_score(knn, X, y, scoring="balanced_accuracy",         # the NEW order
                           cv=workflow._oversampled_fold_splits(5, X, y, random_state=42)).mean()

    assert leaky > 0.75, f"expected the pre-oversampled CV to be inflated, got {leaky:.3f}"
    assert safe < 0.62, f"fold-local oversampling should stay near chance on noise, got {safe:.3f}"


# ---------------------------------------------------------------------------------------------------------------
# Tier 2 - leakage guard (data-driven tier)
# ---------------------------------------------------------------------------------------------------------------
def _price_frame(n=4000, seed=3):
    rng = np.random.RandomState(seed)
    price = np.exp(rng.randn(n) * 1.5 + 10)
    return pd.DataFrame({
        "price": price,
        "price_x2": price * 2,                                   # linear copy
        "log_price": np.log(price),                              # monotone transform: Pearson r << 0.995
        "sqft": price * 0.001 + rng.randn(n) * price.std() * 0.5,  # legitimately related, must be kept
        "noise": rng.randn(n),
        "title": [f"House sold for {p:.1f}" for p in price],      # text embeds the target value
    })


@pytest.mark.parametrize("module", [workflow, gt], ids=["workflow", "ground_truth"])
def test_leakage_guard_flags_copies_and_transforms_but_keeps_real_features(module):
    flagged = module.find_leaky_columns(_price_frame(), "price")
    assert {"price_x2", "log_price", "title"} <= set(flagged)
    assert "sqft" not in flagged and "noise" not in flagged


def test_leakage_guard_is_not_blinded_by_subsampling():
    df = _price_frame(n=20000)                                   # well above the 3000-row text-check cap
    assert "log_price" in workflow.find_leaky_columns(df, "price")


# ---------------------------------------------------------------------------------------------------------------
# Tier 1/3 - the LLM can't break execution
# ---------------------------------------------------------------------------------------------------------------
def test_log_target_predictions_stay_finite_when_a_trial_diverges():
    from sklearn.linear_model import LinearRegression
    X = np.arange(100, dtype=float).reshape(-1, 1)
    y = np.exp(X.ravel() / 20)
    model = workflow.LogTargetPipeline([("model", LinearRegression())]).fit(X, y)
    assert np.isfinite(model.predict(np.array([[1e9]]))).all()


def test_read_csv_smart_handles_seekable_buffers_and_alt_delimiters():
    df, warn = workflow.read_csv_smart(io.BytesIO(b"a;b;c\n1;2;3\n4;5;6\n"))
    assert df.shape == (2, 3) and warn
    df, warn = workflow.read_csv_smart(io.BytesIO(b"a,b\n1,2\n"))
    assert df.shape == (1, 2) and warn is None


def test_deterministic_fallback_exists_and_is_exposed_by_supervisor():
    sup = pytest.importorskip("graph.supervisor")
    assert callable(getattr(sup, "_deterministic_fallback_decision", None))
    assert callable(getattr(sup, "run_supervisor_decision", None))


def test_llm_modules_never_execute_model_output_as_code():
    """'Constrained proposal, deterministic enforcement': no exec()/eval() anywhere the LLM output flows."""
    for name in ("graph/supervisor.py", "graph/model_recommender.py", "graph/workflow.py"):
        path = HERE / name
        if not path.exists():
            pytest.skip(f"{name} not found next to the tests")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        bad = [n.lineno for n in ast.walk(tree)
               if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in {"exec", "eval"}]
        assert not bad, f"{name}: exec/eval at line(s) {bad}"


# ---------------------------------------------------------------------------------------------------------------
# Answer-key parity (mirrors preflight_check.PARITY_FUNCS, but as a test)
# ---------------------------------------------------------------------------------------------------------------
PARITY_FUNCS = ["_task_for_target", "find_leaky_columns", "leakage_columns_to_drop",
                "detect_id_like_columns", "_row_group_ids", "group_aware_train_test_split"]


def _top_level_sources(path: str) -> dict[str, str]:
    src = Path(path).read_text(encoding="utf-8")
    return {n.name: ast.get_source_segment(src, n).replace("\r", "")
            for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}


@pytest.mark.parametrize("func", PARITY_FUNCS)
def test_helper_parity_with_ground_truth(func):
    wf, truth = _top_level_sources(inspect.getsourcefile(workflow)), _top_level_sources(inspect.getsourcefile(gt))
    assert func in wf and func in truth
    assert wf[func] == truth[func], f"{func} drifted between workflow.py and ground_truth.py"


# ---------------------------------------------------------------------------------------------------------------
# Drift guards between control_experiment.py, analyze_control_experiment.py and check_run.py
# ---------------------------------------------------------------------------------------------------------------
def test_conflict_tables_match_analyzer():
    ce = pytest.importorskip("control_experiment")
    an = pytest.importorskip("analyze_control_experiment")
    pairs = {k: (a, b) for k, (a, b, _t) in ce.CONSTRAINT_CONFLICT_CONDITIONS.items()}
    assert pairs == an.CONSTRAINT_GOALS, "constraint-conflict (primary, secondary) pairs drifted between the two files"
    assert all(k.startswith("kwconflict_") for k in ce.KEYWORD_CONFLICT_CONDITIONS)
    for k, (base, _t) in ce.KEYWORD_CONFLICT_CONDITIONS.items():
        assert base in an.FROZEN_CRITERIA, f"{k}: true-intent goal {base!r} has no frozen criteria"


def test_frozen_criteria_fields_are_recorded_columns():
    ce = pytest.importorskip("control_experiment")
    an = pytest.importorskip("analyze_control_experiment")
    derived = {"recommended_model_interpretability_rank"}          # computed by _add_derived_goal_columns
    for goal, specs in an.FROZEN_CRITERIA.items():
        for field, _improve, _violate in specs:
            assert field in ce.FIELDS or field in derived, f"{goal}: criterion field {field!r} is not a CSV column"


def test_fallback_definitions_agree_between_audit_and_analyzer():
    an = pytest.importorskip("analyze_control_experiment")
    cr = pytest.importorskip("check_run")
    cases = [
        {}, {"supervisor_llm_error": "Timeout"}, {"training_llm_error": "404"},
        {"supervisor_fallback_note": "alt model used"}, {"llm_fell_back": "True"}, {"llm_fell_back": "False"},
    ]
    for extra in cases:
        row = {"decision_mode": "llm", **extra}
        mask = an.fallback_row_mask(pd.DataFrame([row]))
        assert bool(mask.iloc[0]) == cr.is_llm_fallback(row), f"audit and analyzer disagree on {extra}"


# ---------------------------------------------------------------------------------------------------------------
# Audit trail, criteria freeze, wording validation and Paraphrase Decision Consistency
# ---------------------------------------------------------------------------------------------------------------
def test_criteria_fingerprint_tracks_content_not_label(monkeypatch):
    an = pytest.importorskip("analyze_control_experiment")
    base = an.criteria_fingerprint()
    assert base == an.criteria_fingerprint()
    monkeypatch.setattr(an, "CRITERIA_VERSION", "some-other-label")
    assert an.criteria_fingerprint() == base, "relabelling the version must not change the content hash"
    monkeypatch.setattr(an, "CRITERIA_TOLERANCE", 0.01)
    assert an.criteria_fingerprint() != base, "editing a criterion parameter must change the hash"


def test_criteria_status_draft_frozen_and_edited(monkeypatch):
    an = pytest.importorskip("analyze_control_experiment")
    monkeypatch.setattr(an, "CRITERIA_FROZEN_HASH", "")
    assert an._criteria_status().startswith("DRAFT")
    monkeypatch.setattr(an, "CRITERIA_FROZEN_HASH", an.criteria_fingerprint()[:12])
    assert an._criteria_status() == "FROZEN"
    monkeypatch.setattr(an, "CRITERIA_TOLERANCE", 0.05)       # edit after the freeze
    assert an._criteria_status().startswith("EDITED AFTER FREEZE")


def test_provenance_and_audit_columns_are_recorded_fields():
    ce = pytest.importorskip("control_experiment")
    for col in ("criteria_version", "criteria_hash", "stimuli_hash", "git_commit", "supervisor_raw_response"):
        assert col in ce.FIELDS, f"{col} is not written to the results CSV"


def test_supervisor_keeps_the_raw_llm_response_on_the_decision():
    src = (HERE / "graph" / "supervisor.py") if (HERE / "graph" / "supervisor.py").exists() else (HERE / "supervisor.py")
    if not src.exists():
        pytest.skip("supervisor.py not found next to the tests")
    text = src.read_text(encoding="utf-8")
    assert 'decision["supervisor_raw_response"]' in text and "raw_supervisor_responses.append" in text


def test_wording_registry_is_blind_complete_and_stable():
    ce = pytest.importorskip("control_experiment")
    an = pytest.importorskip("analyze_control_experiment")
    reg = ce.wording_registry()
    expected_n = (len(ce.CONDITIONS) - 1) + len(ce.PARAPHRASE_CONDITIONS) + len(ce.KEYWORD_CONFLICT_CONDITIONS) \
        + len(ce.CONSTRAINT_CONFLICT_CONDITIONS)
    assert len(reg) == expected_n
    assert len({r["wording_id"] for r in reg}) == len(reg), "wording ids must be unique"
    assert reg == ce.wording_registry(), "ids and order must be deterministic so the answer key can be re-derived"
    for r in reg:
        goals = r["expected"].split("+")
        assert all(g in an.FROZEN_CRITERIA for g in goals), f"{r['condition']}: unknown intended goal {r['expected']!r}"
        if r["wording_type"] == "constraint_conflict":
            assert len(goals) == 2


def test_export_wording_sheet_does_not_leak_condition_names(tmp_path):
    ce = pytest.importorskip("control_experiment")
    out = tmp_path / "sheet.csv"
    ce._export_wording_sheet(out)
    header = out.read_text(encoding="utf-8-sig").splitlines()[0]
    assert header == "wording_id,text,text_sha,rater,label,notes"
    body = out.read_text(encoding="utf-8-sig")
    assert "kwconflict_" not in body and "constraint_" not in body and "_formal" not in body


def test_cohen_kappa_known_values():
    an = pytest.importorskip("analyze_control_experiment")
    assert an._cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == pytest.approx(1.0)
    assert an._cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)
    assert an._cohen_kappa(["a", "a"], ["a", "a"]) is None, "kappa is undefined without label variation"
    assert an._norm_wording_label(" Recall , Simplicity ") == "recall+simplicity"


def _scored_frame():
    cols = ["run_uuid", "dataset", "decision_mode", "supervisor_model", "repeat_idx", "condition", "base_condition",
            "is_adversarial", "final_selected_task", "polynomial_features_enabled", "feature_interactions",
            "recommended_model_interpretability_rank"]
    rows = [
        # repeat 1: baseline has headroom on polynomial features and complexity
        ("b1", "d.csv", "llm", "m", 1, "baseline", None, False, "regression", True, False, 4),
        ("s1", "d.csv", "llm", "m", 1, "simplicity", None, False, "regression", False, False, 2),
        # repeat 2: baseline is already simple; the goal run gets MORE complex
        ("b2", "d.csv", "llm", "m", 2, "baseline", None, False, "regression", False, False, 3),
        ("s2", "d.csv", "llm", "m", 2, "simplicity", None, False, "regression", True, False, 5),
    ]
    return pd.DataFrame(rows, columns=cols)


def test_outcomes_long_has_one_row_per_decision_with_categories():
    an = pytest.importorskip("analyze_control_experiment")
    df = _scored_frame()
    rec = an.score_acceptance(df)
    long_df = an.outcomes_long(rec, df, None)
    assert list(long_df.columns) == an.OUTCOME_LONG_COLUMNS
    own = long_df[long_df["record_role"] == "own"]
    assert len(own) == 6, "3 criteria x 2 scored runs"
    r1 = own[own["run_uuid"] == "s1"].set_index("field")["category"].to_dict()
    r2 = own[own["run_uuid"] == "s2"].set_index("field")["category"].to_dict()
    assert r1 == {"polynomial_features_enabled": "met", "feature_interactions": "no_change",
                  "recommended_model_interpretability_rank": "met"}
    assert r2 == {"polynomial_features_enabled": "forbidden_action", "feature_interactions": "no_change",
                  "recommended_model_interpretability_rank": "worse_than_baseline"}


def test_paraphrase_decision_consistency_hand_computed():
    an = pytest.importorskip("analyze_control_experiment")
    cols = ["dataset", "decision_mode", "repeat_idx", "condition", "base_condition", "best_model", "encoding_type"]
    rows = [
        ("d", "llm", 1, "accuracy", None, "m1", "e1"),
        ("d", "llm", 1, "accuracy_formal", "accuracy", "m1", "e1"),
        ("d", "llm", 1, "accuracy_casual", "accuracy", "m2", "e1"),
        ("d", "llm", 2, "accuracy", None, "m1", "e1"),
        ("d", "llm", 2, "accuracy_formal", "accuracy", "m1", "e2"),
        ("d", "llm", 2, "accuracy_casual", "accuracy", "m1", "e2"),
    ]
    out = an.paraphrase_consistency(pd.DataFrame(rows, columns=cols))
    assert len(out) == 1
    rec = out.iloc[0]
    # repeat 1: best_model pairs agree 1/3, encoding 3/3 -> 2/3.  repeat 2: best_model 3/3, encoding 1/3 -> 2/3.
    assert rec["pdc"] == pytest.approx(2 / 3)
    # one pair of repeats per wording: accuracy 1.0, formal 0.5, casual 0.0 -> 0.5
    assert rec["repeat_consistency"] == pytest.approx(0.5)
    assert rec["n_wordings"] == 3 and rec["n_repeats"] == 2


def test_check_run_blocks_an_edited_goal_wording(tmp_path):
    cr = pytest.importorskip("check_run")
    import csv as _csv
    path = tmp_path / "r.csv"
    fields = ["dataset", "condition", "decision_mode", "repeat_idx", "primary_metric_value", "stimuli_hash"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerow(dict(dataset="d", condition="accuracy", decision_mode="llm", repeat_idx=1, primary_metric_value=0.9, stimuli_hash="aaa"))
        w.writerow(dict(dataset="d", condition="accuracy", decision_mode="llm", repeat_idx=2, primary_metric_value=0.9, stimuli_hash="bbb"))
    res = cr.audit([path], 1, 2, None)
    assert "the goal wording changed" in res["text"] and res["blocking"] >= 1


# ---------------------------------------------------------------------------------------------------------------
# v3 criteria: the recall lever is the ranking metric (generic metric_<name> improve kind)
# ---------------------------------------------------------------------------------------------------------------
def test_metric_kind_is_generic_and_recall_has_headroom_over_an_f1_baseline():
    an = pytest.importorskip("analyze_control_experiment")
    assert an._decision_pair("metric_recall", "recall", "f1") == (True, True)       # moved into the goal state
    assert an._decision_pair("metric_recall", "f1", "f1") == (False, False)         # headroom, did not move
    assert an._decision_pair("metric_recall", "recall", "recall") == (True, None)    # no headroom
    assert an._decision_pair("metric_accuracy", "accuracy", "f1") == (True, True)    # old kind still works


def test_recall_criteria_no_longer_use_imbalance_handling():
    an = pytest.importorskip("analyze_control_experiment")
    assert all(f != "imbalance_handling" for f, _i, _v in an.FROZEN_CRITERIA["recall"])
    assert all(f != "imbalance_handling" for f, _k in an.DECISION_ALIGNMENT_SPEC["recall"])