"""
purge_mode.py - remove all rows of one decision_mode from the per-dataset result CSVs (backup written first) so that
`python run_all.py --quick` (which resumes) re-runs exactly those cells.

Used after the random-baseline fix in supervisor.py: only the `random` rows are stale; llm / deterministic rows stay.
    python purge_mode.py --glob "result/res_v2_quick_*.csv" --mode random
"""
import argparse, csv, glob, shutil, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--glob", required=True)
ap.add_argument("--mode", default="random")
a = ap.parse_args()
for f in sorted(glob.glob(a.glob)):
    p = Path(f)
    if "prepurge" in p.name or "combined" in p.name or "backup" in p.name:
        continue
    with p.open(newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        fields, rows = rd.fieldnames or [], list(rd)
    keep = [r for r in rows if (r.get("decision_mode") or "").strip() != a.mode]
    n = len(rows) - len(keep)
    if n:
        (p.parent / "_archive").mkdir(exist_ok=True)
        shutil.copy2(p, p.parent / "_archive" / f"{p.stem}.prepurge_{a.mode}_{int(time.time())}{p.suffix}")
        with p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader(); w.writerows(keep)
    print(f"{p.name}: removed {n} {a.mode} row(s)")