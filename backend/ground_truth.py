"""
ground_truth.py - everything about "what is correct" in ONE file.

Replaces: pipeline_parity.py + ground_truth.py + correctness_table.py (+ Ground_truth.json).

Sections
  1. GROUND_TRUTH        the answer key (was Ground_truth.json) - edit the dict below
  2. PIPELINE PARITY     leakage / ID-drop / group-aware split helpers shared with autogluon_baseline.py
  3. SCORING             score rows against the answer key, print verdicts, correctness table
  4. CLI                 was correctness_table.py

CLI (same as the old correctness_table.py):
    python ground_truth.py control_experiment_results.csv
    python ground_truth.py blind_run.csv --out correctness.csv --rows
    python ground_truth.py results.csv --ground-truth my_other_truth.json   # optional JSON override

Imports used elsewhere:
    import ground_truth as gt_mod      # preflight_check.py, control_experiment.py (unchanged)
    import ground_truth as pp          # autogluon_baseline.py (was: import pipeline_parity as pp)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

try:
    from sklearn.model_selection import StratifiedGroupKFold
    _HAS_STRATIFIED_GROUP_KFOLD = True
except ImportError:  # scikit-learn < 1.0
    _HAS_STRATIFIED_GROUP_KFOLD = False

try:
    from config import RANDOM_STATE
except ImportError:
    RANDOM_STATE = 42


# =============================================================================
# 1. GROUND TRUTH  (the answer key - EDIT THIS)
# =============================================================================
# Keys are dataset FILE NAMES exactly as in your data folder.
#   target       : the correct target column
#   task         : "classification", "regression", or an exact task name
#   leak_columns : columns the leakage guard SHOULD drop ([] if none)
GROUND_TRUTH: Dict[str, Dict[str, Any]] = {
    "abalone.csv":    {"target": "Rings", "task": "regression",     "leak_columns": []},
    "earthquake.csv": {"target": "alert", "task": "classification", "leak_columns": ["sig", "mmi", "cdi"]},
    "bank.csv":       {"target": "y",     "task": "classification", "leak_columns": ["duration"]},
    "bank_marketing.csv":      {"target": "deposit",            "task": "classification", "leak_columns": ["duration"]},
    "breast_cancer_wdbc.csv":  {"target": "diagnosis",          "task": "classification", "leak_columns": ["id"]},
    "california_housing.csv":  {"target": "median_house_value", "task": "regression",     "leak_columns": []},
    "Automobile_data.csv":     {"target": "price",              "task": "regression",     "leak_columns": []},
    # Added so every dataset in run_all.DATASETS / PILOT_DATASETS has an answer key (targets from run_all.py).
    # leak_columns are [] = "none expected"; VERIFY against your data and edit if the guard should drop something.
    "german_credit.csv":       {"target": "Risk",               "task": "classification", "leak_columns": []},
    "insurance.csv":           {"target": "charges",            "task": "regression",     "leak_columns": []},
    "creditcard_fraud.csv":    {"target": "Class",              "task": "classification", "leak_columns": []},
    "heart_disease.csv":       {"target": "target",             "task": "classification", "leak_columns": []},
    # Extra regression datasets for the paper (see get_regression_datasets.py). No leak columns expected.
    "auto_mpg.csv":            {"target": "mpg",                "task": "regression",     "leak_columns": []},
    "diabetes.csv":            {"target": "target",             "task": "regression",     "leak_columns": []},
    "airfoil_self_noise.csv":  {"target": "sound_pressure_level", "task": "regression",   "leak_columns": []},
    # 54k-row regression set (cut/color/clarity categorical). No leak columns expected (x/y/z/carat correlate with price but stay < 0.995).
    "diamonds.csv":            {"target": "price",              "task": "regression",     "leak_columns": []},
    # v3 pilot / candidate classification sets (see get_pilot_datasets.py). All imbalanced or small-feature on purpose.
    # No leak columns expected: every feature is measured before the outcome. VERIFY with summary.py --leakage-dir.
    "kc1.csv":                 {"target": "defects",            "task": "classification", "leak_columns": []},
    "blood_transfusion.csv":   {"target": "donated",            "task": "classification", "leak_columns": []},
    "pc4.csv":                 {"target": "defective",          "task": "classification", "leak_columns": []},
    "spambase.csv":            {"target": "spam",               "task": "classification", "leak_columns": []},
    "pima_diabetes.csv":       {"target": "outcome",            "task": "classification", "leak_columns": []},
}


# =============================================================================
# 2. PIPELINE PARITY
#    Verbatim copies of graph/workflow.py functions so autogluon_baseline.py can
#    apply the SAME leakage drops, ID drops and split without importing the graph
#    package. If you change these in workflow.py, paste the new versions here.
# =============================================================================
MAX_TARGET_CLASSES = 30

TARGET_LEAKAGE_EXCLUDES: Dict[str, List[str]] = {
    "magnitude": ["title", "sig", "mmi", "cdi", "alert", "tsunami"],
    "alert": ["sig", "mmi", "cdi"],
    # UCI bank-marketing (target "y"): `duration` is the length of the call that produced the
    # outcome, unknown before the call; the dataset documentation says to discard it for any
    # realistic predictive model. Applied only when a `duration` column exists; logged as a
    # hard correction in the report.
    "y": ["duration"],
    # Kaggle/UCI bank-marketing variant whose target column is named "deposit" (bank_marketing.csv). Mirrors workflow.py,
    # so the AutoGluon baseline and summary.py drop `duration` exactly like the pipeline does.
    "deposit": ["duration"],
}

_ID_NAME_TOKENS = {"id", "uuid", "guid", "index", "row_number", "rownum"}


def find_leaky_columns(df: pd.DataFrame, target: str, corr_thresh: float = 0.995,
                       text_hit_thresh: float = 0.5, max_rows: int = 3000) -> Dict[str, str]:
    """Data-driven leakage: near-copies of a numeric target, and text columns
    that embed the target's number or string (title "M 7.0 - ..." for magnitude,
    location "... Chile" for country). Cannot catch partly-derived columns such
    as sig/mmi/cdi — those come from TARGET_LEAKAGE_EXCLUDES."""
    if target not in df.columns:
        return {}
    full_df = df                              # numeric near-copy checks use ALL rows (cheap, vectorised)
    if len(df) > max_rows:                    # the per-row text checks below keep the sample cap (python loops)
        df = df.sample(max_rows, random_state=RANDOM_STATE)
    y = df[target]
    y_num = pd.to_numeric(y, errors="coerce")
    y_continuous = y_num.notna().mean() > 0.9 and y_num.nunique() > 10
    out: Dict[str, str] = {}
    for c in df.columns:
        if c == target:
            continue
        s = df[c]
        m = y.notna() & s.notna()
        if int(m.sum()) < 20:
            continue
        try:
            if pd.api.types.is_numeric_dtype(s) and y_continuous:
                # Full-data Pearson AND Spearman: Pearson catches linear copies; Spearman also catches monotone
                # transforms of the target (log/sqrt/rank of price), whose Pearson r can sit well below the threshold.
                fs, fy = full_df[c], pd.to_numeric(full_df[target], errors="coerce")
                fm = fs.notna() & fy.notna()
                if int(fm.sum()) >= 20:
                    sv, yv = fs[fm].astype(float), fy[fm]
                    rp, rs = sv.corr(yv), sv.corr(yv, method="spearman")
                    best = max(abs(rp) if pd.notna(rp) else 0.0, abs(rs) if pd.notna(rs) else 0.0)
                    if best >= corr_thresh:
                        kind = "pearson" if (pd.notna(rp) and abs(rp) >= corr_thresh) else "spearman/monotone"
                        out[c] = f"near-copy of target (|corr|={best:.3f}, {kind})"
            elif not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                txt = s[m].astype(str)
                if y_continuous:
                    nums = txt.str.findall(r"\d+\.?\d*")
                    hit = float(np.mean([
                        any(abs(float(x) - t) < 0.05 for x in ns) for ns, t in zip(nums, y_num[m].values)
                    ]))
                else:
                    yv = y[m].astype(str)
                    long_enough = yv.str.len() >= 4        # "1"/"no" are substrings of everything
                    if int(long_enough.sum()) < 20:
                        continue
                    hit = float(np.mean([
                        t.lower() in v.lower() for t, v in zip(yv[long_enough], txt[long_enough])
                    ]))
                if hit >= text_hit_thresh:
                    out[c] = f"text embeds the target value in {hit:.0%} of rows"
        except Exception:
            continue
    return out


def leakage_columns_to_drop(df: pd.DataFrame, target: Optional[str]) -> Dict[str, str]:
    if not target or target not in df.columns:
        return {}
    # Tier 1 - data-driven (near-copies of a numeric target; text that embeds the target value).
    found = {c: f"data-driven: {r}" for c, r in find_leaky_columns(df, target).items()}
    # Tier 2 - EXPERT ANNOTATIONS: partly-derived / post-event columns (earthquake sig/mmi/cdi, bank `duration`)
    # that no correlation or text heuristic can prove. Switch off with AUTOML_EXPERT_LEAK_EXCLUDES=0 to run the
    # data-driven-only ablation and report the difference.
    if os.environ.get("AUTOML_EXPERT_LEAK_EXCLUDES", "1") != "0":
        for col in TARGET_LEAKAGE_EXCLUDES.get(str(target).lower(), []):
            if col in df.columns and col != target:
                found.setdefault(col, f"expert annotation: known post-event/derived column for target '{target}'")
    return found


def detect_id_like_columns(
    df: pd.DataFrame,
    target_column: Optional[str],
    schema: Dict[str, Any],
) -> List[str]:
    """
    Flags columns that look like row identifiers rather than real features.
    Deliberately conservative: only drops a column when BOTH conditions hold —
      1. the name matches a common ID pattern (id, _id, uuid, guid, index...)
      2. every value in the column is unique (unique_count == row_count)
    Requiring both avoids false positives like a genuine numeric feature that
    happens to be named oddly. Never flags the target column.
    """
    row_count = len(df)
    dropped: List[str] = []
    for col in df.columns:
        if col == target_column or row_count <= 1:
            continue
        lower = str(col).lower().strip()
        name_matches = lower in _ID_NAME_TOKENS or lower.endswith("_id") or lower.endswith("id")
        summary = schema.get(col, {}) if schema else {}
        unique_count = summary.get("unique_count", df[col].nunique(dropna=True))
        fully_unique = unique_count == row_count
        if name_matches and fully_unique:
            dropped.append(col)
    return dropped


def _row_group_ids(feature_df: pd.DataFrame) -> np.ndarray:
    """Deterministic group id per row, based on FEATURE values only (never
    the target). Two rows share a group id iff every feature column
    matches exactly — that's the definition of "would leak if split apart."
    """
    if feature_df.shape[1] == 0:
        # pd.util.hash_pandas_object(index=False) on a 0-column frame returns
        # a 0-length array regardless of row count, which crashes the Series
        # construction a few lines up the stack with a length-mismatch error
        # instead of explaining what actually went wrong. A genuinely
        # feature-less dataframe means every column got resolved as either
        # the target or a dropped_feature — almost always a target/schema
        # detection bug (e.g. read_tabular_file() falling back to a single
        # mis-delimited column) rather than something the run can proceed
        # from, so fail with a clear, actionable message here instead.
        raise ValueError(
            f"No feature columns remain after removing the target column and "
            f"dropped_features — {feature_df.shape[0]} rows but 0 usable "
            "columns. This usually means the dataset was parsed with the "
            "wrong delimiter (check for a single mega-column) or the target "
            "column was resolved incorrectly."
        )
    return pd.util.hash_pandas_object(feature_df, index=False).values


def group_aware_train_test_split(
    feature_df: pd.DataFrame,
    y: pd.Series,
    test_size: float,
    random_state: int,
    stratify: bool = True,
):
    """
    Drop-in replacement for sklearn's train_test_split(X, y, test_size,
    random_state, stratify=...) that guarantees identical feature rows
    (duplicates) land entirely in train or entirely in test — never split
    across both — while keeping every row (no deletion).

    When stratify=True, tries StratifiedGroupKFold first so class balance
    is preserved as well as group integrity; falls back to a plain
    GroupShuffleSplit (group integrity only) if that's unavailable. Falls
    back to a regular (non-grouped) train_test_split only if there are
    fewer than 2 distinct groups — i.e. there's nothing to group.
    """
    groups = _row_group_ids(feature_df)
    n_groups = len(np.unique(groups))

    if n_groups < 2:
        return train_test_split(
            feature_df, y, test_size=test_size, random_state=random_state,
            stratify=y if stratify else None,
        )

    train_idx = test_idx = None

    if stratify and _HAS_STRATIFIED_GROUP_KFOLD:
        try:
            n_splits = max(2, round(1 / test_size))
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            train_idx, test_idx = next(sgkf.split(feature_df, y, groups))
        except Exception:
            train_idx = test_idx = None

    if train_idx is None:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(gss.split(feature_df, y, groups))

    X_train = feature_df.iloc[train_idx].reset_index(drop=True)
    X_test = feature_df.iloc[test_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)
    return X_train, X_test, y_train, y_test


def validate_target(df: pd.DataFrame, col: str) -> List[str]:
    """Empty list = usable as a target; otherwise the reasons it is not."""
    s = df[col]
    n_labelled = int(s.notna().sum())
    n_unique = int(s.nunique(dropna=True))
    problems: List[str] = []
    if n_labelled < 30:
        problems.append(f"only {n_labelled} labelled rows")
    if n_unique < 2:
        problems.append("constant column")
    if not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        if n_labelled and n_unique / n_labelled > 0.9:
            problems.append("near-unique (ID-like)")
        if n_unique > MAX_TARGET_CLASSES:
            problems.append(f"high-cardinality categorical ({n_unique} classes)")
        counts = s.value_counts()
        if len(counts) and float((counts == 1).mean()) > 0.2:
            problems.append("many classes appear only once")
        if n_labelled and float(s.dropna().astype(str).str.len().mean()) > 40:
            problems.append("free text")
    return problems


def _task_for_target(df: pd.DataFrame, target: str) -> str:
    s = df[target].dropna()
    numeric = pd.to_numeric(s, errors="coerce")
    if len(s) and float(numeric.notna().mean()) >= 0.95:
        n_unique = int(numeric.nunique())
        integer_like = bool((numeric.dropna() % 1 == 0).all())
        if n_unique <= 10 and integer_like:
            return "binary_classification" if n_unique == 2 else "multiclass_classification"
        return "regression"
    return "binary_classification" if s.nunique() == 2 else "multiclass_classification"


# =============================================================================
# 3. SCORING
# =============================================================================
CLASSIFICATION_TASKS = {
    "binary_classification", "multiclass_classification", "multilabel_classification",
}
GROUP_COLS = ["dataset", "decision_mode", "supervisor_model"]


def load_ground_truth(path: str | Path | None = None) -> dict[str, dict]:
    """Answer key. Uses the JSON at `path` if that file exists, otherwise the GROUND_TRUTH
    dict at the top of this file - so the old '--ground-truth ground_truth.json' flags keep
    working whether or not the JSON file is still around."""
    # The JSON used to REPLACE the dict, so any dataset missing from the JSON silently lost its answer key
    # ("correctness not verified"). The JSON now overrides entry by entry; the dict fills the gaps.
    raw = dict(GROUND_TRUTH)
    if path and Path(path).exists():
        raw.update(json.loads(Path(path).read_text(encoding="utf-8")))
    return {k: v for k, v in raw.items() if not str(k).startswith("_")}


def _task_ok(actual: str | None, expected: str | None) -> bool | None:
    if not expected:
        return None
    if not actual:
        return False
    if expected == "classification":
        return actual in CLASSIFICATION_TASKS
    if expected == "regression":
        return actual == "regression"
    return actual == expected


def _split_cols(value) -> set[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return set()
    return {c.strip() for c in str(value).split(",") if c.strip()}


def score_row(row: dict, truth: dict | None) -> dict:
    """Returns target_ok / task_ok / leak_ok (None = not applicable) plus detail."""
    if not truth:
        return {"has_truth": False, "target_ok": None, "task_ok": None, "leak_ok": None,
                "leak_missed": "", "target_corrected_by_guard": False}
    expected_leaks = set(truth.get("leak_columns") or [])
    dropped = _split_cols(row.get("dropped_features"))
    missed = sorted(expected_leaks - dropped)
    hc = str(row.get("hard_corrections_summary") or "")
    return {
        "has_truth": True,
        "target_ok": str(row.get("target_column")) == str(truth.get("target")),
        "task_ok": _task_ok(row.get("final_selected_task"), truth.get("task")),
        "leak_ok": (len(missed) == 0) if expected_leaks else None,
        "leak_missed": ",".join(missed),
        # The guard layer logs target changes as "target_column: <was> -> <now>".
        "target_corrected_by_guard": "target_column:" in hc,
    }


def score_frame(df: pd.DataFrame, gt: dict[str, dict]) -> pd.DataFrame:
    scored = [score_row(r, gt.get(str(r.get("dataset")))) for r in df.to_dict("records")]
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(scored)], axis=1)
    out["run_failed"] = out["errors"].notna() & (out["errors"].astype(str).str.strip() != "") \
        if "errors" in out.columns else False
    return out


def _rate(series: pd.Series) -> str:
    s = series.dropna()
    return "n/a" if s.empty else f"{int(s.astype(bool).sum())}/{len(s)}"


def correctness_table(scored: pd.DataFrame) -> pd.DataFrame:
    keys = [c for c in GROUP_COLS if c in scored.columns]
    rows = []
    for k, g in scored[scored["has_truth"]].groupby(keys, dropna=False):
        rec = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        wrong_after_guard = g[g["target_ok"] == False]  # noqa: E712
        rec.update({
            "runs": len(g),
            "failed_runs": int(g["run_failed"].sum()) if "run_failed" in g else 0,
            "target_correct": _rate(g["target_ok"]),
            "task_correct": _rate(g["task_ok"]),
            "leaks_caught": _rate(g["leak_ok"]),
            "target_fixed_by_guard": int(((g["target_corrected_by_guard"]) & (g["target_ok"] == True)).sum()),  # noqa: E712
            "target_still_wrong": len(wrong_after_guard),
            "resolution_methods": dict(g["target_resolution_method"].value_counts())
            if "target_resolution_method" in g else {},
        })
        rows.append(rec)
    return pd.DataFrame(rows)


def print_row_verdicts(scored: pd.DataFrame) -> int:
    """Per-row PASS/FAIL lines. Returns the number of failing rows."""
    bad = 0
    for r in scored.to_dict("records"):
        tag = f"{r.get('dataset')} | {r.get('decision_mode')}"
        if r.get("supervisor_model"):
            tag += f" | {r.get('supervisor_model')}"
        if not r.get("has_truth"):
            print(f"  [skip] {tag}: no ground truth entry for this dataset")
            continue
        problems = []
        if r.get("run_failed"):
            problems.append(f"run error: {str(r.get('errors'))[:140]}")
        if r.get("target_ok") is False:
            problems.append(f"target={r.get('target_column')!r} (method={r.get('target_resolution_method')})")
        if r.get("task_ok") is False:
            problems.append(f"task={r.get('final_selected_task')!r}")
        if r.get("leak_ok") is False:
            problems.append(f"leak columns NOT dropped: {r.get('leak_missed')}")
        if problems:
            bad += 1
            print(f"  [FAIL] {tag}: " + "; ".join(problems))
        else:
            print(f"  [ ok ] {tag}: target={r.get('target_column')} task={r.get('final_selected_task')} "
                  f"dropped=[{r.get('dropped_features') or ''}]")
    return bad


def report(csv_path: str | Path, gt_path: str | Path | None = None, per_row: bool = True) -> int:
    df = pd.read_csv(csv_path)
    scored = score_frame(df, load_ground_truth(gt_path))
    print("\n" + "=" * 100)
    print(f"GROUND-TRUTH CHECK  ({csv_path})")
    print("=" * 100)
    bad = print_row_verdicts(scored) if per_row else 0
    table = correctness_table(scored)
    if not table.empty:
        print("\nCORRECTNESS TABLE")
        with pd.option_context("display.max_columns", None, "display.width", 220, "display.max_colwidth", 80):
            print(table.to_string(index=False))
    return bad


# =============================================================================
# 4. CLI  (was correctness_table.py)
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Paper table: does the system choose correctly, and do the guards help?")
    ap.add_argument("csv", help="control_experiment.py results CSV (pinned or blind-target)")
    ap.add_argument("--ground-truth", default=None,
                    help="Optional JSON answer key. Default: the GROUND_TRUTH dict in this file.")
    ap.add_argument("--out", default=None, help="Also save the correctness table as CSV")
    ap.add_argument("--rows", action="store_true", help="Also print every row's PASS/FAIL")
    a = ap.parse_args()

    report(a.csv, a.ground_truth, per_row=a.rows)
    if a.out:
        scored = score_frame(pd.read_csv(a.csv), load_ground_truth(a.ground_truth))
        correctness_table(scored).to_csv(a.out, index=False)
        print(f"\nWrote {a.out}")


if __name__ == "__main__":
    main()