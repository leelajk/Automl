"""
Standalone AutoGluon baseline runner (fairness-fixed).

Purpose: the "for context, here's where an established AutoML tool lands on the
same datasets" row of the paper - NOT to win.

What makes this an apples-to-apples comparison (all four were broken before):
  1. SAME SPLIT      - uses the pipeline's own group_aware_train_test_split (duplicate-safe,
                       stratified for classification) with the same RANDOM_STATE / TEST_SIZE,
                       after the same duplicate removal and NaN-target filtering.
  2. SAME FEATURES   - drops the same ID-like columns and the same leaky columns
                       (data-driven find_leaky_columns + TARGET_LEAKAGE_EXCLUDES such as
                       bank `duration`, earthquake `sig/mmi/cdi`) using the pipeline's own code.
  3. SAME METRIC     - scored on the pipeline's primary metric. For binary tasks `f1` is POSITIVE-CLASS F1
                       (positive = sorted-greater label), which is what the pipeline now tunes, ranks and
                       reports (workflow.py, AUTOML_BINARY_AVERAGING=positive); macro-F1 is kept as `f1_macro`.
                       Old pipeline CSVs (before that change) reported macro-F1 as `f1` - do not mix them.
                       multiclass -> f1_macro, regression -> rmse.
  4. SAME CPU BUDGET - num_cpus = config.TRAINING_CPU_CAP (override --cpu-cap), no GPU.
Task type comes from the pipeline's own _task_for_target rule (override with --task-map).

The leakage/split code lives in pipeline_parity.py, generated verbatim from
graph/workflow.py (python gen_parity.py), so this script does NOT import langgraph
or the graph package and can run in a separate minimal venv.

Install (separate venv strongly recommended):
    pip install autogluon.tabular

Usage:
    python autogluon_baseline.py --dataset-dir ./data --ground-truth ground_truth.json
    python autogluon_baseline.py --datasets data/abalone.csv --target-column-map "abalone.csv=Rings" --time-limit 120
"""
from __future__ import annotations

import argparse
import csv
import os
import tempfile
import time
from pathlib import Path
from typing import Optional

try:
    from config import RANDOM_STATE, TEST_SIZE, TARGET_NAME_HINTS
except ImportError:
    RANDOM_STATE, TEST_SIZE = 42, 0.2
    TARGET_NAME_HINTS = ["target", "label", "class", "y", "output", "outcome",
                         "response", "churn", "price", "sale_price", "sales"]
    print("[warn] could not import config.py - using RANDOM_STATE=42, TEST_SIZE=0.2 as fallback. "
          "Your split may not exactly match your main pipeline's.")
try:
    from config import TRAINING_CPU_CAP
except ImportError:
    TRAINING_CPU_CAP = min(4, os.cpu_count() or 1)

# Must match config.PRIMARY_METRIC_BY_TASK (kept local so no config import is required).
PRIMARY_METRIC = {"binary_classification": "f1", "multiclass_classification": "f1_macro", "regression": "rmse"}
AG_EVAL_METRIC = {"f1": "f1", "f1_macro": "f1_macro", "rmse": "root_mean_squared_error"}
AG_PROBLEM_TYPE = {"binary_classification": "binary", "multiclass_classification": "multiclass",
                   "regression": "regression"}

FIELDS = [
    "dataset", "decision_mode", "condition", "target_column", "target_column_guessed",
    "final_selected_task", "problem_type", "primary_metric_name", "primary_metric_value",
    "best_model", "n_rows_raw", "n_duplicates_dropped", "n_rows_train", "n_rows_test",
    "dropped_features", "split_method", "cpu_cap",
    "accuracy", "f1", "f1_macro", "f1_pos", "precision_pos", "recall_pos", "roc_auc", "rmse", "mae", "r2",
    "fit_seconds", "predict_seconds", "time_limit_seconds", "error",
]


def _guess_target_column(columns: list[str]) -> Optional[str]:
    lowered = {c.lower(): c for c in columns}
    for hint in TARGET_NAME_HINTS:
        if hint in lowered:
            return lowered[hint]
    return None


def _read_csv_robust(path: Path):
    """Same delimiter fallback as workflow.read_csv_smart: bank-full.csv is ';'-delimited and a
    plain pd.read_csv gives ONE mega-column (-> 'target not found')."""
    import pandas as pd
    df = pd.read_csv(path)
    if df.shape[1] == 1:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                sample = f.read(65536)
            sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            if sep != ",":
                redf = pd.read_csv(path, sep=sep)
                if redf.shape[1] > 1:
                    print(f"  [info] {path.name}: single column with ',' -> re-read with {sep!r} ({redf.shape[1]} columns)")
                    df = redf
        except Exception:  # noqa: BLE001 - best effort, same as the pipeline
            pass
    return df


def run_one(path: Path, target_map: dict, task_map: dict, time_limit: int, cpu_cap: int,
            keep_duplicates: bool, allow_guess: bool) -> dict:
    import numpy as np
    import pandas as pd
    from sklearn import metrics as skm
    from autogluon.tabular import TabularPredictor
    import ground_truth as pp

    row = {f: None for f in FIELDS}
    row.update({"dataset": path.name, "decision_mode": "autogluon_baseline", "condition": "n/a",
                "time_limit_seconds": time_limit, "cpu_cap": cpu_cap})

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = _read_csv_robust(path)
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        row["error"] = f"unsupported file type: {suffix}"
        return row
    row["n_rows_raw"] = len(df)

    # ── target ─────────────────────────────────────────────────────────────
    guessed = False
    target = target_map.get(path.name)
    if target is None:
        target, guessed = _guess_target_column(list(df.columns)), True
        if not allow_guess:
            row["error"] = (f"no pinned target for {path.name}. Pass --target-column-map "
                            f"'{path.name}=<col>' or --ground-truth (or --allow-guessed-target).")
            return row
    if target is None or target not in df.columns:
        row["error"] = f"target {target!r} not found in columns"
        return row
    row["target_column"], row["target_column_guessed"] = target, guessed

    # ── duplicates, same default as the pipeline (duplicate_handling=drop_duplicates) ──
    if not keep_duplicates:
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        row["n_duplicates_dropped"] = before - len(df)

    # ── task + metric, same rule as the pipeline ───────────────────────────
    task = task_map.get(path.name) or pp._task_for_target(df, target)
    if task not in PRIMARY_METRIC:
        row["error"] = f"task {task!r} is not supported by this baseline (use binary/multiclass/regression)"
        return row
    primary = PRIMARY_METRIC[task]
    row["final_selected_task"], row["problem_type"] = task, AG_PROBLEM_TYPE[task]
    row["primary_metric_name"] = primary
    is_clf = task != "regression"

    # ── same feature drops as the pipeline: ID-like columns, then leakage guard ──
    dropped = list(pp.detect_id_like_columns(df, target, {}))
    leaky = pp.leakage_columns_to_drop(df, target)
    feats = [c for c in df.columns if c != target]
    leak_new = {c: r for c, r in leaky.items() if c not in dropped}
    if feats and not [c for c in feats if c not in dropped and c not in leak_new]:
        leak_new = {}                     # same "would leave nothing" escape hatch as the pipeline
    dropped += list(leak_new)
    row["dropped_features"] = ",".join(dropped)
    feature_df = df.drop(columns=[target, *dropped], errors="ignore")
    if feature_df.shape[1] == 0:
        row["error"] = "no feature columns left after drops"
        return row

    # ── target prep + NaN filter, same as prepare_supervised_target + valid_mask ──
    y = df[target]
    if is_clf:
        y = y.where(y.isna(), y.astype(str))
    else:
        y = pd.to_numeric(y, errors="coerce")
    valid = y.notna()
    feature_df, y = feature_df[valid].reset_index(drop=True), y[valid].reset_index(drop=True)

    # ── same split as the pipeline ─────────────────────────────────────────
    can_stratify = is_clf and y.nunique() > 1
    X_train, X_test, y_train, y_test = pp.group_aware_train_test_split(
        feature_df, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=can_stratify)
    row["split_method"] = "group_aware" + ("+stratified" if can_stratify else "")
    row["n_rows_train"], row["n_rows_test"] = len(X_train), len(X_test)
    train_df = X_train.assign(**{target: y_train.values})

    # ── fit: same metric, capped CPUs ──────────────────────────────────────
    # Positive class = sorted-greater label (workflow.py's convention for f1_pos / roc_auc / tuning).
    pos_label = sorted(y.astype(str).unique().tolist())[-1] if task == "binary_classification" else None
    pred_kwargs = dict(
        label=target, problem_type=AG_PROBLEM_TYPE[task], eval_metric=AG_EVAL_METRIC[primary],
        path=str(Path(tempfile.gettempdir()) / "autogluon_baseline" / path.stem), verbosity=1)
    if pos_label is not None:
        pred_kwargs["positive_class"] = pos_label
    t0 = time.time()
    try:
        try:
            predictor = TabularPredictor(**pred_kwargs)
        except TypeError:                      # older AutoGluon: no positive_class kwarg
            pred_kwargs.pop("positive_class", None)
            predictor = TabularPredictor(**pred_kwargs)
        predictor.fit(train_df, time_limit=time_limit, num_cpus=cpu_cap, num_gpus=0)
    except Exception as exc:  # noqa: BLE001 - one failed dataset shouldn't kill the batch
        row["error"] = f"fit failed: {exc}"
        return row
    row["fit_seconds"] = round(time.time() - t0, 3)
    try:
        lb = predictor.leaderboard(silent=True)
        row["best_model"] = lb.iloc[0]["model"] if not lb.empty else predictor.model_best
    except Exception:  # noqa: BLE001
        row["best_model"] = predictor.model_best

    # ── predict + score with sklearn on the pipeline's metric definitions ──
    t1 = time.time()
    try:
        y_pred = predictor.predict(X_test)
        proba = predictor.predict_proba(X_test) if task == "binary_classification" else None
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"predict failed: {exc}"
        return row
    row["predict_seconds"] = round(time.time() - t1, 3)

    try:
        if is_clf:
            yt, yp = y_test.astype(str).values, pd.Series(y_pred).astype(str).values
            row["accuracy"] = skm.accuracy_score(yt, yp)
            row["f1_macro"] = skm.f1_score(yt, yp, average="macro", zero_division=0)
            if task == "binary_classification":
                # Binary headline f1 = positive-class F1 (matches the pipeline's tuning scorer and reported metric).
                row["f1_pos"] = skm.f1_score(yt, yp, pos_label=pos_label, zero_division=0)
                row["precision_pos"] = skm.precision_score(yt, yp, pos_label=pos_label, zero_division=0)
                row["recall_pos"] = skm.recall_score(yt, yp, pos_label=pos_label, zero_division=0)
                row["f1"] = row["f1_pos"]
                ag_pos = str(predictor.positive_class)     # AUC uses AutoGluon's own class/column pair
                row["roc_auc"] = skm.roc_auc_score((yt == ag_pos).astype(int), proba[predictor.positive_class].values)
        else:
            yt, yp = y_test.astype(float).values, np.asarray(y_pred, dtype=float)
            row["rmse"] = float(np.sqrt(skm.mean_squared_error(yt, yp)))
            row["mae"] = skm.mean_absolute_error(yt, yp)
            row["r2"] = skm.r2_score(yt, yp)
        # control_experiment.py stores primary_metric_value as HIGHER-IS-BETTER (rmse is negated); match it so one table works.
        row["primary_metric_value"] = -row[primary] if primary == "rmse" else row[primary]
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"scoring failed: {exc}"
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", default=None)
    ap.add_argument("--datasets", default=None, help="Comma-separated dataset paths")
    ap.add_argument("--target-column-map", default=None, help="'file.csv=Col,other.csv=Col2'")
    ap.add_argument("--task-map", default=None,
                    help="Optional 'file.csv=regression' overrides (binary_classification|multiclass_classification|regression)")
    ap.add_argument("--ground-truth", default=None,
                    help="ground_truth.json: used as the target map for datasets not in --target-column-map")
    ap.add_argument("--allow-guessed-target", action="store_true")
    ap.add_argument("--keep-duplicates", action="store_true",
                    help="Do not drop duplicate rows (only if your pipeline runs used duplicate_handling=keep)")
    ap.add_argument("--time-limit", type=int, default=300, help="AutoGluon fit time_limit per dataset (s)")
    ap.add_argument("--cpu-cap", type=int, default=TRAINING_CPU_CAP,
                    help=f"CPU threads for AutoGluon (default: config.TRAINING_CPU_CAP = {TRAINING_CPU_CAP})")
    ap.add_argument("--out", default="autogluon_baseline_results.csv")
    args = ap.parse_args()

    def _parse(s):
        out = {}
        for pair in (s or "").split(","):
            if "=" in pair:
                k, v = pair.split("=", 1)
                out[k.strip()] = v.strip()
        return out

    target_map, task_map = {}, _parse(args.task_map)
    if args.ground_truth:
        import ground_truth as gtm
        for name, spec in gtm.load_ground_truth(args.ground_truth).items():
            if spec.get("target"):
                target_map[name] = spec["target"]
    target_map.update(_parse(args.target_column_map))     # explicit flag wins

    if args.dataset_dir:
        datasets = sorted(p for p in Path(args.dataset_dir).glob("*")
                          if p.suffix.lower() in {".csv", ".parquet", ".xlsx", ".xls"})
        if not datasets:
            raise SystemExit(f"No dataset files found under --dataset-dir {args.dataset_dir}")
    elif args.datasets:
        datasets = [Path(p.strip()) for p in args.datasets.split(",") if p.strip()]
    else:
        raise SystemExit("Provide --dataset-dir or --datasets")

    print(f"AutoGluon on {len(datasets)} dataset(s): time_limit={args.time_limit}s, cpu_cap={args.cpu_cap}, "
          f"test_size={TEST_SIZE}, random_state={RANDOM_STATE}")
    rows = []
    for p in datasets:
        print(f"\n[{p.name}] running...", flush=True)
        row = run_one(p, target_map, task_map, args.time_limit, args.cpu_cap,
                      args.keep_duplicates, args.allow_guessed_target)
        print(f"  -> {'ERROR: ' + row['error'] if row.get('error') else 'OK'} | target={row.get('target_column')} "
              f"| task={row.get('final_selected_task')} | {row.get('primary_metric_name')}={row.get('primary_metric_value')} "
              f"| dropped=[{row.get('dropped_features')}] | model={row.get('best_model')}")
        rows.append(row)

    with Path(args.out).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {Path(args.out).resolve()}")
    if any(r.get("error") for r in rows):
        print("[warn] some datasets errored - check the 'error' column before citing numbers.")
    if any(r.get("target_column_guessed") for r in rows):
        print("[warn] some targets were GUESSED - pin them before citing numbers.")


if __name__ == "__main__":
    main()