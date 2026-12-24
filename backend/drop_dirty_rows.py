import csv, shutil, sys, time
from collections import Counter
from pathlib import Path

ds = sys.argv[1]
dry = "--dry-run" in sys.argv
p = Path(f"result/res_v2_quick_{ds}.csv")

with p.open(newline="", encoding="utf-8") as f:
    rd = csv.DictReader(f)
    fields = rd.fieldnames
    rows = list(rd)

dirty = [r for r in rows if "dirty" in (r.get("git_commit") or "")]
keep = [r for r in rows if "dirty" not in (r.get("git_commit") or "")]
print(f"{ds}: {len(dirty)} dirty row(s) of {len(rows)}")
for k, v in sorted(Counter((r.get("condition"), r.get("decision_mode")) for r in dirty).items(), key=str):
    print("   ", k, v)

if dry:
    print("dry run: nothing changed")
elif dirty:
    Path("result/_archive").mkdir(exist_ok=True)
    backup = f"result/_archive/{p.stem}.predirty_{int(time.time())}{p.suffix}"
    shutil.copy2(p, backup)
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(keep)
    print(f"removed {len(dirty)} row(s); backup at {backup}")
