import csv
GOALS = {"accuracy", "simplicity", "recall"}

def rd(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return {r["wording_id"]: (r.get("label") or "").strip() for r in csv.DictReader(f)}

def legal(x):
    if x in GOALS | {"unclear"}:
        return True
    a, _, b = x.partition("+")
    return a in GOALS and b in GOALS and a != b

a, b = rd("wording_labels_rater1.csv"), rd("wording_labels_rater2.csv")
ids = sorted(a)
for n, d in (("rater1", a), ("rater2", b)):
    bad = [i for i in ids if not d.get(i) or not legal(d[i])]
    print(n, "blank/illegal:", bad or "none")
n = len(ids)
po = sum(a[i] == b.get(i) for i in ids) / n
pe = sum((list(a.values()).count(c) / n) * (list(b.values()).count(c) / n) for c in set(a.values()) | set(b.values()))
k = 1.0 if pe == 1 else (po - pe) / (1 - pe)
print(f"agreement {po:.0%}  kappa {k:.2f}  (gate needs >= 0.60)")
print("disagreements:", [(i, a[i], b.get(i)) for i in ids if a[i] != b.get(i)] or "none")
