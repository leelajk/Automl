"""Post hoc DAR sensitivity (paper, Table 6). Run from backend/: python sensitivity.py"""
import glob

import numpy as np
import pandas as pd

import analyze_control_experiment as a


def no_recall_outcome(outcomes):
    kept = [o for g, f, o in outcomes if not (g == "recall" and f == "recall")]
    return np.mean([o == "improved" for o in kept]) if kept else np.nan


for label, pattern in [("first LLM, rules, random", "../results/res_v2_quick_*.csv"),
                       ("second LLM", "../results/res_v2_alt_combined.csv")]:
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(pattern))], ignore_index=True)
    rec = a.score_acceptance(a._add_derived_goal_columns(df))
    rec = rec[rec["role"] == "own"].copy()
    rec["no_outcome"] = rec["field_outcomes"].apply(no_recall_outcome)
    keys = ["wording_type", "decision_mode"]

    cells = rec.groupby(keys + ["target", "dataset"])["dar_strict"].mean()
    per_goal = cells.groupby(level=[0, 1, 2]).mean()
    per_dataset = rec.groupby(keys + ["dataset"])[["dar_strict", "no_outcome"]].mean()
    table = per_dataset.groupby(level=[0, 1]).mean()
    table["equal_goal"] = per_goal.groupby(level=[0, 1]).mean()

    print(f"\n== {label} ==\nDAR by target:\n{per_goal.round(3).to_string()}")
    print(f"\nDAR (reported, without recall outcome, equal goal weight):\n{table.round(3).to_string()}")

    if "random" in set(rec["decision_mode"]):
        d = per_dataset.loc["original", "no_outcome"].unstack(0)
        for ref in ("random", "deterministic"):
            diff = (d["llm"] - d[ref]).to_numpy()
            mean, lo, hi = a._cluster_bootstrap_ci(diff, 10000, 12345)
            p = a._sign_flip_p(diff)[0]
            print(f"LLM - {ref}, no recall outcome: {mean:+.3f} [{lo:+.3f}, {hi:+.3f}] p={p:.3f}")
