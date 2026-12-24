from __future__ import annotations
import argparse
import re
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

# ── Thresholds (state these explicitly in the paper if you cite this check) ──
OUTLIER_FRACTION_THRESHOLD = 0.02      # >2% of numeric values outside 1.5*IQR whiskers counts as "has outliers"
MISSING_FRACTION_THRESHOLD = 0.01      # >1% missing cells counts as "has missing values"
IMBALANCE_RATIO_THRESHOLD = 1.5        # majority:minority ratio above this counts as "imbalanced"
HIGH_CARDINALITY_THRESHOLD = 20        # a categorical column with more unique values than this counts as "high cardinality"
DUPLICATE_FRACTION_THRESHOLD = 0.01    # >1% duplicate rows counts as "has duplicates"


# ──────────────────────────────────────────────────────────────────────────
# 1. Real dataset statistics (independent of what the supervisor claims)
# ──────────────────────────────────────────────────────────────────────────

def _load_dataset(path: Path) -> Optional[pd.DataFrame]:
    try:
        suffix = path.suffix.lower()
        if suffix in {".csv", ".tsv"}:
            sep = "\t" if suffix == ".tsv" else ","
            return pd.read_csv(path, sep=sep)
        if suffix == ".parquet":
            return pd.read_parquet(path)
        if suffix == ".xlsx":
            return pd.read_excel(path)
    except Exception as exc:  # noqa: BLE001 — one unreadable file shouldn't kill the whole report
        print(f"[warn] could not read {path.name}: {exc}")
        return None
    print(f"[warn] unrecognized file type for {path.name}, skipping")
    return None


def profile_dataset(path: Path, target_column_hint: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Computes real, ground-truth statistics about a dataset, independent of
    anything the LLM claimed about it."""
    df = _load_dataset(path)
    if df is None or df.empty:
        return None

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns

    # Outlier fraction: mean, across numeric columns, of the fraction of
    # values falling outside 1.5*IQR whiskers (standard Tukey rule).
    outlier_fractions = []
    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) < 4:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            outlier_fractions.append(0.0)
            continue
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        frac = ((series < lower) | (series > upper)).mean()
        outlier_fractions.append(frac)
    # Use the MAX across numeric columns, not the mean — "this dataset has
    # outliers" is a claim about whether ANY column shows them, and averaging
    # across many clean columns would dilute one genuinely outlier-heavy one.
    outlier_fraction = float(np.max(outlier_fractions)) if outlier_fractions else None

    missing_fraction = float(df.isna().mean().mean())
    duplicate_fraction = float(df.duplicated().mean())

    max_categorical_cardinality = None
    if len(categorical_cols) > 0:
        # Exclude likely-ID columns (near-unique values) since those aren't
        # what "high cardinality encoding" reasoning is usually about.
        card = {c: df[c].nunique(dropna=True) for c in categorical_cols if df[c].nunique(dropna=True) < len(df) * 0.9}
        if card:
            max_categorical_cardinality = max(card.values())

    class_imbalance_ratio = None
    target_col = target_column_hint if target_column_hint in df.columns else None
    if target_col is None:
        # Best-effort guess: common target-like column names
        for candidate in ("target", "label", "class", "y"):
            if candidate in df.columns:
                target_col = candidate
                break
    if target_col is not None:
        _tgt = df[target_col].dropna()
        # Only meaningful for a class-like target. On a continuous/high-cardinality numeric target (e.g. abalone
        # Rings) value_counts() yields a spurious "imbalance" ratio between the most and least common values.
        if not pd.api.types.is_numeric_dtype(_tgt) or _tgt.nunique() <= 20:
            counts = _tgt.value_counts()
            if len(counts) >= 2 and counts.iloc[-1] > 0:
                class_imbalance_ratio = float(counts.iloc[0] / counts.iloc[-1])

    return {
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "outlier_fraction": outlier_fraction,
        "missing_fraction": missing_fraction,
        "duplicate_fraction": duplicate_fraction,
        "max_categorical_cardinality": max_categorical_cardinality,
        "class_imbalance_ratio": class_imbalance_ratio,
    }


def build_dataset_profiles(dataset_names: list[str], dataset_dir: Path, target_hints: dict[str, str]) -> dict[str, Optional[dict]]:
    profiles = {}
    for name in dataset_names:
        path = dataset_dir / name
        if not path.exists():
            print(f"[warn] '{name}' not found under --dataset-dir {dataset_dir}; data-consistency checks for it will be skipped.")
            profiles[name] = None
            continue
        profiles[name] = profile_dataset(path, target_column_hint=target_hints.get(name))
    return profiles


# ──────────────────────────────────────────────────────────────────────────
# 2. Topic definitions: keyword -> (decision check, data check)
# ──────────────────────────────────────────────────────────────────────────

def _decision_outlier(row: pd.Series) -> Optional[bool]:
    val = row.get("outlier_strategy")
    if pd.isna(val):
        return None
    return str(val).strip().lower() not in {"none", "", "nan"}


def _data_outlier(stats: dict) -> Optional[bool]:
    frac = stats.get("outlier_fraction")
    return None if frac is None else frac > OUTLIER_FRACTION_THRESHOLD


def _decision_missing(row: pd.Series) -> Optional[bool]:
    num = row.get("missing_value_numeric")
    cat = row.get("missing_value_categorical")
    if pd.isna(num) and pd.isna(cat):
        return None
    # Any explicit strategy counts as "the LLM addressed missingness"; the
    # interesting failure mode is claiming missingness motivated a strategy
    # when the data has ~0% missing.
    return True


def _data_missing(stats: dict) -> Optional[bool]:
    frac = stats.get("missing_fraction")
    return None if frac is None else frac > MISSING_FRACTION_THRESHOLD


def _decision_imbalance(row: pd.Series) -> Optional[bool]:
    val = row.get("imbalance_handling")
    if pd.isna(val):
        return None
    return str(val).strip().lower() not in {"none", "", "nan"}


def _data_imbalance(stats: dict) -> Optional[bool]:
    ratio = stats.get("class_imbalance_ratio")
    return None if ratio is None else ratio > IMBALANCE_RATIO_THRESHOLD


def _decision_cardinality(row: pd.Series) -> Optional[bool]:
    val = row.get("encoding_type")
    if pd.isna(val):
        return None
    return str(val).strip().lower() in {"ordinal", "frequency"}


def _data_cardinality(stats: dict) -> Optional[bool]:
    card = stats.get("max_categorical_cardinality")
    return None if card is None else card > HIGH_CARDINALITY_THRESHOLD


def _decision_duplicate(row: pd.Series) -> Optional[bool]:
    val = row.get("duplicate_handling")
    if pd.isna(val):
        return None
    return str(val).strip().lower() == "drop_duplicates"


def _data_duplicate(stats: dict) -> Optional[bool]:
    frac = stats.get("duplicate_fraction")
    return None if frac is None else frac > DUPLICATE_FRACTION_THRESHOLD


def _decision_scaling_robust(row: pd.Series) -> Optional[bool]:
    val = row.get("scaling_method")
    if pd.isna(val):
        return None
    return str(val).strip().lower() == "robust"


def _data_scaling_robust(stats: dict) -> Optional[bool]:
    # Robust scaling is specifically motivated by outliers -> same data check.
    return _data_outlier(stats)


def _decision_simplicity(row: pd.Series) -> Optional[bool]:
    # No single decision field means "simple" — treated as a data-side-only
    # check against n_features_used, reported qualitatively rather than a
    # hard pass/fail against another field.
    return None


TOPICS: dict[str, dict[str, Any]] = {
    "outliers": {
        "keywords": ["outlier", "extreme value", "anomalous value"],
        "decision_check": _decision_outlier,
        "data_check": _data_outlier,
        "decision_field": "outlier_strategy",
        "data_field": "outlier_fraction",
    },
    "missing_values": {
        "keywords": ["missing value", "missing data", "null value", "impute"],
        "decision_check": _decision_missing,
        "data_check": _data_missing,
        "decision_field": "missing_value_numeric/categorical",
        "data_field": "missing_fraction",
    },
    "class_imbalance": {
        "keywords": ["imbalance", "imbalanced", "minority class", "class weight"],
        "decision_check": _decision_imbalance,
        "data_check": _data_imbalance,
        "decision_field": "imbalance_handling",
        "data_field": "class_imbalance_ratio",
    },
    "high_cardinality": {
        "keywords": ["high cardinality", "many categories", "cardinality"],
        "decision_check": _decision_cardinality,
        "data_check": _data_cardinality,
        "decision_field": "encoding_type",
        "data_field": "max_categorical_cardinality",
    },
    "duplicates": {
        "keywords": ["duplicate row", "duplicate record", "duplicated"],
        "decision_check": _decision_duplicate,
        "data_check": _data_duplicate,
        "decision_field": "duplicate_handling",
        "data_field": "duplicate_fraction",
    },
    "robust_scaling": {
        "keywords": ["robust scal"],
        "decision_check": _decision_scaling_robust,
        "data_check": _data_scaling_robust,
        "decision_field": "scaling_method",
        "data_field": "outlier_fraction",
    },
}


def _find_topics(reasoning_text: str) -> list[str]:
    text = reasoning_text.lower()
    hits = []
    for topic, spec in TOPICS.items():
        if any(kw in text for kw in spec["keywords"]):
            hits.append(topic)
    return hits


# ──────────────────────────────────────────────────────────────────────────
# 3. Main check
# ──────────────────────────────────────────────────────────────────────────

def run_reasoning_quality_check(df: pd.DataFrame, profiles: dict[str, Optional[dict]]) -> pd.DataFrame:
    records = []
    for _, row in df.iterrows():
        reasoning = str(row.get("reasoning_summary") or "").strip()
        if not reasoning:
            continue
        topics_found = _find_topics(reasoning)
        if not topics_found:
            continue

        dataset_name = row.get("dataset")
        stats = profiles.get(dataset_name)

        for topic in topics_found:
            spec = TOPICS[topic]
            decision_ok = spec["decision_check"](row)
            data_ok = spec["data_check"](stats) if stats else None

            if decision_ok is None and data_ok is None:
                status = "unverifiable"
            elif decision_ok is False:
                status = "inconsistent_decision"  # claimed the topic but decision doesn't reflect it
            elif data_ok is False:
                status = "inconsistent_data"      # claimed the topic but the data doesn't show it
            else:
                status = "consistent"

            records.append({
                "run_uuid": row.get("run_uuid"),
                "dataset": dataset_name,
                "condition": row.get("condition"),
                "decision_mode": row.get("decision_mode"),
                "topic": topic,
                "status": status,
                "decision_field": spec["decision_field"],
                "decision_value": row.get(spec["decision_field"].split("/")[0]),
                "data_field": spec["data_field"],
                "data_value": (stats or {}).get(spec["data_field"]),
                "reasoning_snippet": reasoning[:300],
            })

    return pd.DataFrame.from_records(records)


def print_summary(report: pd.DataFrame) -> None:
    if report.empty:
        print("No topic keywords matched in any reasoning_summary — nothing to check. "
              "This may mean the reasoning text is terse; consider loosening TOPICS keywords.")
        return

    print("Consistency rate by topic (excludes 'unverifiable'):\n")
    for topic, topic_df in report.groupby("topic"):
        verifiable = topic_df[topic_df["status"] != "unverifiable"]
        n_total = len(topic_df)
        n_verifiable = len(verifiable)
        n_consistent = (verifiable["status"] == "consistent").sum()
        rate = n_consistent / n_verifiable if n_verifiable else float("nan")
        print(f"  {topic:18s} n_mentions={n_total:4d}  n_verifiable={n_verifiable:4d}  consistent_rate={rate:.1%}" if n_verifiable else f"  {topic:18s} n_mentions={n_total:4d}  (no verifiable cases — all unverifiable)")

    overall = report[report["status"] != "unverifiable"]
    if not overall.empty:
        overall_rate = (overall["status"] == "consistent").mean()
        n_topics = report["topic"].nunique()
        print(f"\nOverall reasoning-consistency rate across all topics: {overall_rate:.1%} (n={len(overall)} verifiable claims)")
        sentence = (
            "Suggested paper sentence (edit numbers before using):\n"
            '  "Across {n} verifiable reasoning claims spanning {t} topics, {rate} of the LLM\'s stated '
            "justifications matched both its own decisions and the dataset's actual statistical properties "
            "(Tukey-rule outliers, missingness, class imbalance ratio > {imb}, categorical cardinality > {card})."
        ).format(n=len(overall), t=n_topics, rate=f"{overall_rate:.1%}", imb=IMBALANCE_RATIO_THRESHOLD, card=HIGH_CARDINALITY_THRESHOLD)
        print("\n" + sentence)

    n_flagged = (report["status"].isin(["inconsistent_decision", "inconsistent_data"])).sum()
    print(f"\n{n_flagged} run(s) flagged for manual review (inconsistent_decision or inconsistent_data). "
          "Spot-check these by hand before citing the consistency rate — this script is a triage tool, not ground truth.")

    print("\nSample flagged cases (up to 15):")
    flagged = report[report["status"].isin(["inconsistent_decision", "inconsistent_data"])].head(15)
    for _, r in flagged.iterrows():
        print(
            f"  [{r['dataset']} | {r['condition']} | {r['decision_mode']} | topic={r['topic']} | {r['status']}] "
            f"decision({r['decision_field']})={r['decision_value']} actual({r['data_field']})={r['data_value']}\n"
            f"      reasoning: {r['reasoning_snippet']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True, help="control_experiment_results.csv from control_experiment.py")
    parser.add_argument("--dataset-dir", required=True, help="Directory containing the original dataset files referenced by the 'dataset' column")
    parser.add_argument("--out", default="reasoning_quality_report.csv", help="Where to write the full per-claim report CSV")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    if "reasoning_summary" not in df.columns:
        raise SystemExit("This CSV has no 'reasoning_summary' column — re-run control_experiment.py to capture it.")

    dataset_names = sorted(df["dataset"].dropna().unique().tolist())

    # Best-effort target-column hints, one per dataset, from the most common
    # non-null target_column reported for llm-mode runs on that dataset.
    target_hints: dict[str, str] = {}
    if "target_column" in df.columns:
        for name, group in df.groupby("dataset"):
            modes = group["target_column"].dropna()
            if not modes.empty:
                target_hints[name] = modes.mode().iat[0]

    profiles = build_dataset_profiles(dataset_names, Path(args.dataset_dir), target_hints)

    report = run_reasoning_quality_check(df, profiles)
    report.to_csv(args.out, index=False)
    print(f"Wrote {len(report)} claim-level rows to {args.out}\n")
    print("=" * 78)
    print_summary(report)


if __name__ == "__main__":
    main()