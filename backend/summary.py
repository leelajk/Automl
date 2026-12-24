"""
summary.py - one script for the goal-wording ablation (Track 1) write-up. Two independent parts:

PART A  results summary (control_experiment.py output CSVs)
  Aggregates rows that are otherwise easy to eyeball wrong, and flags when a group of
  supposedly-identical repeats didn't agree on the same target column, which silently
  invalidates any mean/std computed over them (e.g. the earlier "recall" condition looked
  unstable because target_resolution_method flip-flopped between "supervisor" and
  "supervisor_last_resort_guess"). Computes nothing control_experiment.py doesn't already
  put in the CSV.

PART B  leakage audit (enabled with --leakage-dir), per dataset:
  tier 1  columns the DATA-DRIVEN guard flags (near-copy of target, text embedding the target value)
  tier 2  columns only the EXPERT-ANNOTATION list (TARGET_LEAKAGE_EXCLUDES) drops
  MI      mutual information of every feature with the target (a DIAGNOSTIC ranking, not a drop
          rule), so you can show whether the expert-annotated columns really are unusually
          informative (and say honestly if they are not).
  Honest framing this supports: the guard is two-tier. find_leaky_columns() is NOT mutual-information
  based (it uses |corr| >= 0.995 on numeric targets and a target-value-in-text check); partly-derived
  columns (earthquake sig/mmi/cdi, bank `duration`) cannot be proven by it and come from the expert list.
  Part B needs ground_truth.py next to this file (no langgraph needed); Part A does not.

Usage:
    python summary.py control_experiment_results.csv
    python summary.py results_a.csv results_b.csv --out summary_table.csv
    python summary.py --leakage-dir ./data --ground-truth ground_truth.json
    python summary.py results.csv --leakage-dir ./data        # both parts in one run
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

GROUP_COLS = ["dataset", "decision_mode", "supervisor_model", "condition"]
# Metrics are only comparable within one (target, task, primary metric). Any
# aggregate below is split on these so a mean/std can never silently mix RMSE
# on one target with macro-F1 on another.
COMPARABILITY_COLS = ["target_column", "final_selected_task", "primary_metric_name"]
METRIC_COLS = ["primary_metric_value", "accuracy", "f1", "f1_macro", "recall", "precision", "balanced_accuracy", "roc_auc", "rmse", "mae", "r2"]
DECISION_FIELDS = [
    "final_selected_task", "target_column", "best_model", "recommended_model",
    "model_families", "encoding_type", "scaling_method", "imbalance_handling",
    "cv_strategy",
]


# ======================================================================================
# PART A - results summary
# ======================================================================================
def load(paths: list[str]) -> pd.DataFrame:
    frames = []
    for p in paths:
        path = Path(p)
        if not path.exists():
            print(f"[warn] {p} not found — skipping")
            continue
        frames.append(pd.read_csv(path))
    if not frames:
        raise SystemExit("No readable CSVs given.")
    return pd.concat(frames, ignore_index=True)


def stability_report(df: pd.DataFrame) -> None:
    print("\n" + "=" * 100)
    print("DECISION STABILITY — per (dataset, decision_mode, supervisor_model, condition) group, how "
          "often did repeats disagree on target / task / primary metric?")
    print("=" * 100)
    comp = [c for c in COMPARABILITY_COLS if c in df.columns]
    if not comp or "repeat_idx" not in df.columns:
        print("[skip] no target_column/final_selected_task/repeat_idx columns found.")
        return

    rows, unstable_any = [], False
    for keys, group in df.groupby(GROUP_COLS, dropna=False):
        combos = group[comp].fillna("NA").astype(str).apply(lambda r: " | ".join(r), axis=1)   # NaN-safe (failed cells have no target)
        counts = combos.value_counts()
        n = len(group)
        flip_rate = 1 - counts.iloc[0] / n          # share of repeats off the modal config
        rows.append({**dict(zip(GROUP_COLS, keys)), "n": n, "distinct_configs": len(counts),
                     "flip_rate": round(flip_rate, 3), "modal_config": counts.index[0]})
        if len(counts) > 1:
            unstable_any = True
            label = " | ".join(f"{k}={v}" for k, v in zip(GROUP_COLS, keys))
            print(f"  UNSTABLE  {label}  ({n} repeats) -> {counts.to_dict()}")
    if not unstable_any:
        print("  All groups agreed on target, task and primary metric across repeats.")
    else:
        print("\n  Flagged groups mix incomparable metrics; the summary table below already splits them "
              "by (target, task, metric) so no mean/std spans a flip. Report flip_rate as a result, or "
              "pin the target (--target-column-map) to remove it.")
    with pd.option_context("display.max_columns", None, "display.width", 220, "display.max_colwidth", 70):
        print("\n" + pd.DataFrame(rows).to_string(index=False))


def field_flip_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Per decision field: within each group of repeats, the share of repeats that
    disagree with the group's modal value. Averaged over groups, this is the NOISE
    FLOOR for that field: differences between wording conditions only mean something
    if they clearly exceed it."""
    fields = [f for f in DECISION_FIELDS if f in df.columns]
    rows = []
    for keys, group in df.groupby(GROUP_COLS, dropna=False):
        n = len(group)
        if n < 2:
            continue
        for f in fields:
            counts = group[f].fillna("NA").astype(str).value_counts()
            rows.append({**dict(zip(GROUP_COLS, keys)), "field": f, "n": n,
                         "flip_rate": round(1 - counts.iloc[0] / n, 3), "modal_value": counts.index[0]})
    return pd.DataFrame(rows)


def flip_rate_report(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 100)
    print("PER-FIELD DECISION FLIP RATE ACROSS REPEATS (noise floor) - share of repeats that disagree "
          "with the modal value of the same (dataset, mode, supervisor, condition) group")
    print("=" * 100)
    flips = field_flip_rates(df)
    if flips.empty:
        print("[skip] need >= 2 repeats per group and at least one decision-field column.")
        return flips
    overall = flips.groupby("field")["flip_rate"].agg(["mean", "max", "count"]).round(3).sort_values("mean", ascending=False)
    overall.columns = ["mean_flip_rate", "max_flip_rate", "n_groups"]
    print(overall.to_string())
    print("\n  A wording effect on a field is only credible if the cross-condition change in that field "
          "is clearly larger than its mean_flip_rate here. Use enough repeats per group for this to be stable.")
    return flips


def goal_keyword_bug_check(df: pd.DataFrame) -> None:
    """Older runs treated any goal containing 'explain'/'interpret'/'simpl' (including a
    deliverables list such as 'Feature importance/explainability') as a simplicity goal, which
    can promote a simpler model. Flag rows where recommended_model != best_model so they can be
    checked before being attributed to goal wording."""
    if not {"recommended_model", "best_model"} <= set(df.columns):
        return
    diff = df[df["recommended_model"].astype(str) != df["best_model"].astype(str)]
    print("\n" + "=" * 100)
    print("RECOMMENDED != BEST - rows to check against the old goal-keyword bug (pre-patch runs only)")
    print("=" * 100)
    if diff.empty:
        print("  None: recommended_model equals best_model on every row.")
        return
    cols = [c for c in ["dataset", "decision_mode", "supervisor_model", "condition", "best_model", "recommended_model"] if c in diff.columns]
    print(f"  {len(diff)} of {len(df)} row(s) differ. If these runs predate the goal_requests_simplicity() fix, "
          "the difference may come from the keyword bug, not the goal wording:")
    with pd.option_context("display.max_columns", None, "display.width", 220):
        print(diff[cols].drop_duplicates().to_string(index=False))


def condition_summary(df: pd.DataFrame) -> pd.DataFrame:
    present_metrics = [c for c in METRIC_COLS if c in df.columns]
    comp = [c for c in COMPARABILITY_COLS if c in df.columns]
    agg = {c: ["mean", "std", "count"] for c in present_metrics}
    summary = df.groupby(GROUP_COLS + comp, dropna=False).agg(agg)
    summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
    return summary.reset_index()


def _modal(group: pd.DataFrame, field: str):
    """Modal value of `field` across a group's repeats, and the share of repeats that hold it."""
    counts = group[field].fillna("NA").astype(str).value_counts()
    return counts.index[0], counts.iloc[0] / len(group)


def what_changed_vs_baseline(df: pd.DataFrame) -> None:
    print("\n" + "=" * 100)
    print("WHAT CHANGED ACROSS CONDITIONS - MODAL decision values (over all repeats) that differ from the "
          "'baseline' condition, within the same (dataset, decision_mode, supervisor_model). "
          "Percentages = share of repeats holding that modal value; a low share means the modal value is itself unstable.")
    print("=" * 100)
    fields = [f for f in DECISION_FIELDS if f in df.columns]
    if not fields or "condition" not in df.columns:
        print("[skip] no comparable decision-field columns found.")
        return

    key_cols = ["dataset", "decision_mode", "supervisor_model"]
    for keys, group in df.groupby(key_cols, dropna=False):
        if "baseline" not in set(group["condition"]):
            continue
        base_group = group[group["condition"] == "baseline"]
        label = " | ".join(f"{k}={v}" for k, v in zip(key_cols, keys))
        printed_header = False
        for condition, cond_group in group.groupby("condition"):
            if condition == "baseline":
                continue
            diffs = []
            for f in fields:
                bv, bs = _modal(base_group, f)
                cv, cs = _modal(cond_group, f)
                if bv != cv:
                    diffs.append(f"{f}: {bv!r} ({bs:.0%}) -> {cv!r} ({cs:.0%})")
            if diffs:
                if not printed_header:
                    print(f"\n  {label}")
                    printed_header = True
                print(f"    [{condition}] (n_base={len(base_group)}, n_cond={len(cond_group)}) " + "; ".join(diffs))


GUARD_FIELDS = [  # (key in the supervisor's raw JSON, CSV column holding the post-pipeline value)
    ("final_selected_task", "final_selected_task"),
    ("target_column", "target_column"),
    ("imbalance_handling", "imbalance_handling"),
    ("scaling_method", "scaling_method"),
    ("outlier_strategy", "outlier_strategy"),
    ("encoding_type", "encoding_type"),
    ("polynomial_features.enabled", "polynomial_features_enabled"),
    ("feature_interactions", "feature_interactions"),
]


def _parse_raw_supervisor(raw):
    """-> (tag, decision dict). Raw format from supervisor.py: '[model|prompt=neutral|silently_defaulted=a,b] {json}'."""
    if not isinstance(raw, str) or not raw.strip():
        return "", None
    raw = raw.split("\n---\n")[0]
    m = re.match(r"\[([^\]]*)\]\s*", raw)
    tag, body = (m.group(1), raw[m.end():]) if m else ("", raw)
    body = re.sub(r"<think>.*?</think>", "", body, flags=re.DOTALL | re.IGNORECASE)
    mj = re.search(r"\{.*\}", body, re.DOTALL)
    if not mj:
        return tag, None
    try:
        return tag, json.loads(mj.group(0))
    except Exception:  # noqa: BLE001
        return tag, None


def _norm_val(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    s = str(v).strip().lower()
    return {"true": "true", "false": "false", "1": "true", "0": "false"}.get(s, s)


def guard_report(df: pd.DataFrame) -> None:
    """How often does the saved CSV value (after normalisation, the training-plan LLM and the workflow guards)
    differ from what the supervisor LLM literally returned, and how often did the supervisor leave a field
    unusable so the deterministic heuristic filled it in ('silently_defaulted' tag)?"""
    print("\n" + "=" * 100)
    print("PRE- vs POST-GUARD DECISIONS (llm rows with a saved raw supervisor response)")
    print("=" * 100)
    if "supervisor_raw_response" not in df.columns or "decision_mode" not in df.columns:
        print("[skip] no supervisor_raw_response column.")
        return
    llm = df[(df["decision_mode"] == "llm") & df["supervisor_raw_response"].notna()]
    if llm.empty:
        print("[skip] no llm rows with a raw response.")
        return
    rows, defaulted = [], {}
    n_unparsed = 0
    for _, r in llm.iterrows():
        tag, dec = _parse_raw_supervisor(r["supervisor_raw_response"])
        if dec is None:
            n_unparsed += 1
            continue
        for part in tag.split("|"):
            if part.startswith("silently_defaulted="):
                for f in part.split("=", 1)[1].split(","):
                    defaulted[f] = defaulted.get(f, 0) + 1
        for raw_key, col in GUARD_FIELDS:
            if col not in df.columns:
                continue
            cur = dec
            for k in raw_key.split("."):
                cur = cur.get(k) if isinstance(cur, dict) else None
            pre, post = _norm_val(cur), _norm_val(r.get(col))
            rows.append({"field": raw_key, "pre": pre, "post": post, "changed": pre != post})
    n = len(llm) - n_unparsed
    print(f"{n} parsable llm rows ({n_unparsed} unparsable).")
    if rows:
        t = pd.DataFrame(rows).groupby("field")["changed"].agg(["sum", "count"])
        t["rate"] = (t["sum"] / t["count"]).round(3)
        print("\nShare of rows where the saved value differs from the supervisor's own answer:")
        print(t.rename(columns={"sum": "n_changed", "count": "n"}).to_string())
        print("\n  imbalance_handling also changes legitimately: the training-plan LLM overrides it after the "
              "supervisor, so a change there is not necessarily a workflow guard.")
    if defaulted:
        print("\nFields the supervisor left unusable (missing / placeholder / outside the allowed set), so the "
              "deterministic heuristic's value was used instead, by field:")
        print(pd.Series(defaulted).sort_values(ascending=False).to_string())
    else:
        print("\nNo silently_defaulted tags found (rows predate the tag, or every field was usable).")


def run_results_summary(args: argparse.Namespace) -> None:
    df = load(args.csv_paths)
    print(f"Loaded {len(df)} row(s) from {len(args.csv_paths)} file(s).")
    # Failed cells (e.g. killed by the cell timeout) have no metrics/decisions; they would form bogus "NA | NA | NA" groups.
    if "primary_metric_value" in df.columns:
        failed = df["primary_metric_value"].isna()
        if failed.any():
            print(f"[info] excluding {int(failed.sum())} failed row(s) (no primary_metric_value) from all statistics.")
            df = df[~failed].reset_index(drop=True)
    # Experiment Lab clones repeat 1 for deterministic cells (same metrics AND timings). Counting clones as independent
    # samples makes mean/std/flip-rate look far tighter than they are, so drop them unless asked.
    if "is_cloned_repeat" in df.columns and not args.include_cloned:
        cloned = df["is_cloned_repeat"].astype(str).str.lower().eq("true")
        if cloned.any():
            print(f"[info] excluding {int(cloned.sum())} cloned-repeat row(s) from all statistics "
                  f"(--include-cloned to keep them).")
            df = df[~cloned].reset_index(drop=True)

    stability_report(df)
    flips = flip_rate_report(df)
    goal_keyword_bug_check(df)
    guard_report(df)

    print("\n" + "=" * 100)
    print("PER-CONDITION METRIC SUMMARY (mean / std / n) — split by target/task/metric")
    print("=" * 100)
    summary = condition_summary(df)
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(summary.to_string(index=False))

    what_changed_vs_baseline(df)

    if args.out:
        summary.to_csv(args.out, index=False)
        print(f"\nWrote condition summary to {args.out}")
        if flips is not None and not flips.empty:
            flip_path = str(Path(args.out).with_name(Path(args.out).stem + "_flip_rates.csv"))
            flips.to_csv(flip_path, index=False)
            print(f"Wrote per-field flip rates to {flip_path}")


# ======================================================================================
# PART B - leakage audit
# ======================================================================================
def _read(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    df = pd.read_csv(path)
    if df.shape[1] == 1:                      # e.g. bank-full.csv is ';'-delimited
        try:
            sep = csv.Sniffer().sniff(open(path, encoding="utf-8", errors="ignore").read(65536), delimiters=",;\t|").delimiter
            redf = pd.read_csv(path, sep=sep)
            df = redf if redf.shape[1] > 1 else df
        except Exception:  # noqa: BLE001
            pass
    return df


def mi_table(df: pd.DataFrame, target: str, gt, max_rows: int = 5000) -> pd.DataFrame:
    from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
    if len(df) > max_rows:
        df = df.sample(max_rows, random_state=gt.RANDOM_STATE if hasattr(gt, "RANDOM_STATE") else 42)
    y = df[target]
    feats = df.drop(columns=[target])
    X = feats.copy()
    discrete = []
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c]):
            X[c] = X[c].fillna(X[c].median())
            discrete.append(False)
        else:
            X[c] = pd.factorize(X[c].astype(str))[0]
            discrete.append(True)
    y_num = pd.to_numeric(y, errors="coerce")
    is_reg = gt._task_for_target(df, target) == "regression"
    mi = (mutual_info_regression(X, y_num.fillna(y_num.median()), discrete_features=discrete, random_state=0)
          if is_reg else mutual_info_classif(X, pd.factorize(y.astype(str))[0], discrete_features=discrete, random_state=0))
    out = pd.DataFrame({"feature": X.columns, "mutual_info_nats": mi}).sort_values("mutual_info_nats", ascending=False)
    out["rank"] = range(1, len(out) + 1)
    return out.reset_index(drop=True)


def run_leakage_audit(args: argparse.Namespace) -> None:
    import ground_truth as gt   # imported here so Part A works without ground_truth.py / langgraph

    truth = gt.load_ground_truth(args.ground_truth)
    rows = []
    prev_env = os.environ.get("AUTOML_EXPERT_LEAK_EXCLUDES")
    try:
        for p in sorted(Path(args.leakage_dir).glob("*")):
            if p.name not in truth or not truth[p.name].get("target"):
                continue
            target = truth[p.name]["target"]
            df = _read(p).drop_duplicates().reset_index(drop=True)
            if target not in df.columns:
                print(f"[skip] {p.name}: target {target!r} not in columns")
                continue
            tier1 = gt.find_leaky_columns(df, target)
            os.environ["AUTOML_EXPERT_LEAK_EXCLUDES"] = "1"
            both = gt.leakage_columns_to_drop(df, target)
            tier2 = {c: r for c, r in both.items() if c not in tier1}
            mi = mi_table(df, target, gt)
            print(f"\n=== {p.name}  target={target}")
            print(f"  tier 1 (data-driven): {tier1 or 'none'}")
            print(f"  tier 2 (expert only): {sorted(tier2) or 'none'}")
            print("  top mutual information with target (diagnostic):")
            print(mi.head(args.top).to_string(index=False))
            for c in tier2:
                r = mi[mi.feature == c]
                if len(r):
                    print(f"  expert-dropped {c!r}: MI rank {int(r['rank'].iloc[0])}/{len(mi)}")
            rows.append({"dataset": p.name, "target": target, "tier1_data_driven": ",".join(tier1),
                         "tier2_expert_only": ",".join(sorted(tier2)),
                         "top_mi_features": ",".join(mi.head(args.top).feature)})
    finally:                                   # don't leak the env flag into anything else in this process
        if prev_env is None:
            os.environ.pop("AUTOML_EXPERT_LEAK_EXCLUDES", None)
        else:
            os.environ["AUTOML_EXPERT_LEAK_EXCLUDES"] = prev_env
    pd.DataFrame(rows).to_csv(args.leakage_out, index=False)
    print(f"\nWrote {args.leakage_out}")


# ======================================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv_paths", nargs="*", help="Part A: one or more control_experiment.py output CSVs")
    parser.add_argument("--include-cloned", action="store_true", help="Keep is_cloned_repeat rows in the statistics (not recommended).")
    parser.add_argument("--out", default=None, help="Optional path to also save the condition-summary table as CSV")
    # Part B
    parser.add_argument("--leakage-dir", default=None, help="Part B: dataset directory; enables the leakage audit")
    parser.add_argument("--ground-truth", default="ground_truth.json", help="Part B: ground-truth JSON")
    parser.add_argument("--top", type=int, default=6, help="Part B: how many top-MI features to show")
    parser.add_argument("--leakage-out", default="leakage_audit.csv", help="Part B: output CSV path")
    args = parser.parse_args()

    if not args.csv_paths and not args.leakage_dir:
        parser.error("give at least one results CSV (Part A) and/or --leakage-dir (Part B)")

    if args.csv_paths:
        run_results_summary(args)
    if args.leakage_dir:
        run_leakage_audit(args)


if __name__ == "__main__":
    main()