"""
get_pilot_datasets.py - download the extra classification datasets and write them to backend/sample_data/.

    python get_pilot_datasets.py --backend-dir .                 # the 2 PILOT sets (kc1, blood_transfusion)
    python get_pilot_datasets.py --backend-dir . --set paper     # the 3 extra PAPER candidates
    python get_pilot_datasets.py --backend-dir . --set all

Needs internet and scikit-learn (fetch_openml). Run it on your machine; the sandbox I work in has no web access.

WHY THESE DATASETS (each answers a specific hole in the heart-disease pilot)
  The pilot's recall / accuracy criteria only exist on classification targets, and the paper set currently has just 4
  classification datasets (breast_cancer_wdbc, german_credit, bank_marketing, creditcard_fraud). With 4 datasets the
  smallest two-sided p an exact sign-flip test can reach is 2/2^4 = 0.125, so no recall/accuracy claim can ever be
  significant. 6 datasets is the absolute minimum (2/2^6 = 0.031) and Holm correction needs more.

  PILOT (criteria are tuned on these; never add them to the paper set)
    kc1               2109 x 21 numeric, minority/majority 326/1783 = 0.18   imbalanced + wide
                      -> tests whether imbalance_handling follows the data. NOT a simplicity test: 21 numeric columns
                         project to 252 polynomial columns (> POLY_MAX_PROJECTED_COLUMNS=200) so workflow.py always
                         switches polynomial features off, and the deterministic fallback only enables them for <= 8.
    blood_transfusion 748 x 4 numeric, 178/570 = 0.31                        imbalanced + narrow
                      -> the simplicity levers (polynomial_features, feature_interactions) have headroom here: the
                         deterministic baseline turns them ON (1 < 4 <= 8) and 14 projected columns are allowed.
                         (Monetary = 250 x Frequency exactly; that is a feature-feature copy, not target leakage.)
    heart_disease     (already there) balanced (~0.9) -> the control for "does the LLM still weight classes?"

  PAPER candidates (--set paper; not used to tune anything)
    pc4               1458 x 37 numeric, ~0.14       imbalanced + wide
    spambase          4601 x 57 numeric, ~0.65       near balanced, widest
    pima_diabetes     768 x 8 numeric,  ~0.54        near balanced; 8 features + the numeric target = 9 profile columns,
                                                     just above the deterministic poly/interaction ceiling of 8

Every dataset is checked against the shape / class counts I could verify (kc1, blood_transfusion: exact; others:
ranges). A mismatch stops the script, so you never run an experiment on the wrong file.
"""
import argparse
import math
import sys
from pathlib import Path

import pandas as pd

# name -> dict(openml id, rename map for target, expected shape, class-count check, set)
REGISTRY = {
    "kc1": dict(
        set="pilot", data_id=1067, target="defects", shape=(2109, 22),
        counts_exact=(1783, 326),                      # majority, minority (OpenML: 84.54% most frequent class)
        positive=lambda v: str(v).strip().lower() in {"true", "yes", "1", "y"},
    ),
    "blood_transfusion": dict(
        set="pilot", data_id=1464, target="donated", shape=(748, 5),
        counts_exact=(570, 178),
        rename={"V1": "Recency", "V2": "Frequency", "V3": "Monetary", "V4": "Time"},
        positive=lambda v: str(v).strip() == "2",      # OpenML codes "donated in March 2007" as 2
    ),
    "pc4": dict(
        set="paper", data_id=1049, target="defective", shape=(1458, 38),
        ratio_range=(0.10, 0.20),
        positive=lambda v: str(v).strip().lower() in {"true", "yes", "1", "y"},
    ),
    "spambase": dict(
        set="paper", data_id=44, target="spam", shape=(4601, 58),
        ratio_range=(0.60, 0.70),
        positive=lambda v: str(v).strip() == "1",
    ),
    "pima_diabetes": dict(
        set="paper", data_id=37, target="outcome", shape=(768, 9),
        counts_exact=(500, 268),
        positive=lambda v: "pos" in str(v).strip().lower() or str(v).strip() == "1",
    ),
}


def fetch(name, spec, fetch_openml):
    b = fetch_openml(data_id=spec["data_id"], as_frame=True, parser="auto")
    df = b.frame.copy()
    tcol = b.target_names[0]
    if df.shape != spec["shape"]:
        raise SystemExit(f"[{name}] shape {df.shape} != expected {spec['shape']}: this is not the dataset I verified "
                         f"(OpenML id {spec['data_id']}). Nothing written.")
    df = df.rename(columns={**spec.get("rename", {}), tcol: spec["target"]})
    df[spec["target"]] = df[spec["target"]].map(spec["positive"]).astype(int)    # 0/1, positive class = 1
    vc = df[spec["target"]].value_counts()
    maj, mino = int(vc.max()), int(vc.min())
    if "counts_exact" in spec and (maj, mino) != spec["counts_exact"]:
        raise SystemExit(f"[{name}] class counts {(maj, mino)} != expected {spec['counts_exact']}. Nothing written.")
    ratio = mino / maj
    if "ratio_range" in spec and not (spec["ratio_range"][0] <= ratio <= spec["ratio_range"][1]):
        raise SystemExit(f"[{name}] minority/majority {ratio:.3f} outside the expected {spec['ratio_range']}. Nothing written.")
    return df


def describe(name, df, target):
    """What the pipeline will see, using the SAME rules as supervisor.py / workflow.py, so the table below is a
    prediction you can compare with the pilot CSV (target_class_ratio, polynomial_features_enabled, ...)."""
    feats = df.drop(columns=[target])
    n_num = int(feats.select_dtypes(include="number").shape[1])          # what workflow.py expands (feature_df)
    # supervisor._deterministic_fallback counts profile["numeric_columns"], which also contains a numeric 0/1 target
    # (infer_semantic_type only recodes name-hinted integer columns with >= 3 values), so the target counts there.
    n_num_profile = int(df.select_dtypes(include="number").shape[1])
    vc = df[target].value_counts()
    ratio = vc.min() / vc.max()
    poly_cols = sum(math.comb(n_num + k - 1, k) for k in (1, 2))
    det_imb = "class_weight_balanced" if ratio < 0.5 else "none"            # supervisor.IMBALANCE_RATIO_THRESHOLD
    det_poly = "ON" if 1 < n_num_profile <= 8 else "off"                            # deterministic fallback rule
    poly_allowed = "yes" if poly_cols <= 200 else "NO (hard-corrected off)"  # workflow.POLY_MAX_PROJECTED_COLUMNS
    print(f"  {name:18s} rows={len(df):5d} numeric_features={n_num:3d} class_ratio={ratio:.3f} | "
          f"deterministic: imbalance={det_imb}, poly/interactions={det_poly} | "
          f"poly {poly_cols} cols allowed={poly_allowed}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend-dir", default=".")
    ap.add_argument("--set", choices=["pilot", "paper", "all"], default="pilot")
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    a = ap.parse_args()
    try:
        from sklearn.datasets import fetch_openml
    except ImportError:
        sys.exit("scikit-learn is required: pip install scikit-learn")
    out_dir = Path(a.backend_dir) / "sample_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [n for n, s in REGISTRY.items() if a.set == "all" or s["set"] == a.set]
    print(f"Writing {len(names)} dataset(s) to {out_dir.resolve()}\n")
    for n in names:
        spec = REGISTRY[n]
        dest = out_dir / f"{n}.csv"
        if dest.exists() and not a.force:
            print(f"[skip] {dest.name} exists (use --force)")
            describe(n, pd.read_csv(dest), spec["target"])
            continue
        try:
            df = fetch(n, spec, fetch_openml)
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001
            sys.exit(f"[{n}] download failed ({type(exc).__name__}: {exc}). Open https://www.openml.org/d/{spec['data_id']}, "
                     f"download the CSV and save it as {dest} with the target column renamed to '{spec['target']}' "
                     f"(0/1, 1 = positive class).")
        df.to_csv(dest, index=False)
        print(f"[ok]   {dest.name}: {df.shape[0]} rows x {df.shape[1]} cols, target '{spec['target']}'")
        describe(n, df, spec["target"])
    print("\nGround-truth entries and run_all.py lists were added by apply_v3_pilot_fixes.py.")
    print("Pilot run:  python run_all.py --pilot --only kc1.csv,blood_transfusion.csv,heart_disease.csv")


if __name__ == "__main__":
    main()