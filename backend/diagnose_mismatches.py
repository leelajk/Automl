import argparse, glob, re
import pandas as pd

# Only live per-dataset result files count. Snapshots (".backup_", ".prepurge_", "_prepurge_", "BEFORE_RERUN")
# and multi-dataset merges ("all", "combined") must never be audited: a merged file has no single expected task.
_SKIP = re.compile(r"(backup|prepurge|before_rerun)", re.I)
_MERGED = {"all", "combined"}


def _is_live(path: str) -> bool:
    stem = path.replace("\\", "/").split("/")[-1]
    stem = stem.split("res_v2_quick_")[-1].rsplit(".csv", 1)[0]
    return not _SKIP.search(stem) and stem.lower() not in _MERGED

ap = argparse.ArgumentParser()
ap.add_argument("--glob", default="result/res_v2_quick_*.csv")
a = ap.parse_args()

pd.set_option("display.width", 250, "display.max_colwidth", 90)
files = [f for f in sorted(glob.glob(a.glob)) if _is_live(f)]
print(f"auditing {len(files)} live file(s); skipped "
      f"{len(glob.glob(a.glob)) - len(files)} snapshot/merged file(s)")
all_mm = []

for f in files:
    d = pd.read_csv(f)
    if "dataset" in d and d.dataset.nunique() > 1:
        print(f"\n[skip] {f}: holds {d.dataset.nunique()} datasets, no single expected task")
        continue
    det = d[d.decision_mode == "deterministic"].final_selected_task.dropna()
    if det.empty:
        continue
    expected = det.mode().iloc[0]
    llm = d[d.decision_mode == "llm"].copy()
    bad = llm[llm.final_selected_task != expected].copy()
    name = f.split("res_v2_quick_")[-1].replace(".csv", "")
    print(f"\n=== {name}  expected task = {expected}  LLM mismatches = {len(bad)}")
    if bad.empty:
        continue
    bad["dataset_name"], bad["expected"] = name, expected
    all_mm.append(bad)
    print(bad.groupby(["condition", bad.final_selected_task.fillna("<crashed>")])
             .size().unstack(fill_value=0).to_string())

    crashed = bad[bad.errors.notna() & (bad.errors.astype(str).str.len() > 0)] if "errors" in bad else bad.iloc[0:0]
    if len(crashed):
        cols = ["condition", "repeat_idx", "final_selected_task", "imbalance_handling",
                "polynomial_features_enabled", "feature_interactions",
                "n_features_used", "best_model_fit_seconds"]
        print("\n-- failed rows (look for resampling / polynomial blow-up) --")
        print(crashed[[c for c in cols if c in crashed]].to_string())
        print(crashed.errors.astype(str).str[:160].to_string())

if all_mm:
    out = pd.concat(all_mm)
    keep = ["dataset_name", "condition", "repeat_idx", "expected", "final_selected_task",
            "target_column", "primary_metric_name", "supervisor_raw_response"]
    out[[c for c in keep if c in out]].to_csv("result/mismatch_findings.csv", index=False)
    print("\nWrote result/mismatch_findings.csv")
    print(out.groupby(["dataset_name", "condition"]).size().to_string())