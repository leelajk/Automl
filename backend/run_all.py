"""
run_all.py - run the whole experiment on the 8 paper datasets, merge, analyze.

Put next to control_experiment.py (backend/), with CSVs in backend/sample_data/ and ground_truth.json in backend/.

  python run_all.py --dry-run               # print the exact commands, run nothing
  python run_all.py --quick                 # 5 repeats, no paraphrase conditions  (recommended first full pass)
  python run_all.py                         # 3 repeats + paraphrase conditions     (long: many hours)
  python run_all.py --only abalone.csv,bank_marketing.csv
  python run_all.py --skip-preflight
  python run_all.py --merge-only            # just audit + analyze the single results file
  python run_all.py --parallel              # NOT recommended on a laptop
  python run_all.py --pilot                 # PILOT_DATASETS (not in the paper set) -> result/res_v2_pilot_all.csv
  python run_all.py --quick --cell-timeout-seconds 5400
                                            # raise the per-cell hard timeout (default 1500s) for big datasets,
                                            # e.g. california_housing / bank_marketing in random mode
  python run_all.py --gate                  # readiness % + claim verdicts from the finished files (reads --quick results)
  python run_all.py --wording               # EXTEND the quick files with paraphrase + adversarial + keyword-conflict +
                                            # constraint-conflict goals (llm + deterministic)
  python run_all.py --alt-model qwen/qwen2.5-72b-instruct --only breast_cancer_wdbc.csv,Automobile_data.csv
                                            # second model family, llm mode only, wording conditions -> res_v2_alt_all.csv

Safe to re-run after a crash/shutdown: --retry-failed implies --resume, so finished cells are skipped and
failed cells (timeouts, API errors) are retried.

Self-checking: after every dataset the output is audited (check_run.py). Cells where the LLM silently fell back to the
deterministic path, failed cells and missing cells are removed/re-run automatically (up to MAX_PASSES). The analysis
only runs when the audit is clean (or with --force-analyze); results go to analysis_<mode>.txt, audit to audit_<mode>.txt.

Protocol (report this in the paper):
  * --seed-per-repeat : each repeat uses its own split/model seed, so repeats give real variance
                        (with the old fixed seed, llm/deterministic repeats were identical copies).
  * --tuning-profile fast, --max-workers 1, AUTOML_CPU_CAP defaults to 2 (override with the env var).
  * ONE results file PER DATASET: result/res_v2_quick_<dataset>.csv (full: res_v2_full_<dataset>.csv, alt: res_v2_alt_<dataset>.csv).
    Snapshots (.backup_/.prepurge_/.prealign_) go to result/_archive/, so result/ holds exactly one live CSV per dataset
    (plus the derived res_v2_quick_combined.csv written for analysis).
"""
import argparse
import ctypes
import glob
import os
import subprocess
import sys
import time
from pathlib import Path

import check_run

PY = sys.executable
HERE = Path(__file__).resolve().parent
os.chdir(HERE)                      # so relative paths work no matter where it is launched from
DATA = "sample_data"                # backend\sample_data\
GROUND_TRUTH = "ground_truth.json"

# small/fast first so you get results early
DATASETS = [
    ("breast_cancer_wdbc.csv", "diagnosis"),      # clf
    ("insurance.csv", "charges"),                 # reg
    ("auto_mpg.csv", "mpg"),                      # reg, ~398 rows
    ("diabetes.csv", "target"),                   # reg, 442 rows
    ("airfoil_self_noise.csv", "sound_pressure_level"),   # reg, 1503 rows
    ("german_credit.csv", "Risk"),                # clf
    ("abalone.csv", "Rings"),                     # reg
    ("bank_marketing.csv", "deposit"),            # clf
    ("california_housing.csv", "median_house_value"),   # reg
    ("creditcard_fraud.csv", "Class"),            # clf, 50k-row subsample, highly imbalanced
    ("diamonds.csv", "price"),                    # reg, 53,940 rows (largest; kept last)
]
# --pilot: NOT in the paper set (criteria were frozen on it); never add it to DATASETS
PILOT_DATASETS = [
    ("heart_disease.csv", "target"),
    ("kc1.csv", "defects"),                       # clf, 2109 rows, 21 numeric features, minority/majority ~0.18
    ("blood_transfusion.csv", "donated"),         # clf, 748 rows, 4 numeric features (poly/interaction headroom), ~0.31
]
RESULT_DIR = r"C:\Users\thedo\Downloads\automl_fullstack11\automl_fullstack1\backend\result"  # every CSV / audit / analysis file goes here (backend\result)

QUICK = False
PILOT = False
WORDING = False        # extend res_v2_quick_* with paraphrase+adversarial goals (llm,deterministic only)
ALT_MODEL = None       # run the supervisor with this (different-family) model into res_v2_alt_*
REPEATS_QUICK, REPEATS_FULL, REPEATS_PILOT = 5, 3, 3
N_BASE_CONDITIONS, N_PARAPHRASE = 4, 6   # baseline/accuracy/simplicity/recall ; 6 reworded goals (--include-paraphrase)
N_ADVERSARIAL, N_KW_CONFLICT, N_CONSTRAINT_CONFLICT = 3, 3, 3   # --include-adversarial / -keyword-conflict / -constraint-conflict
CONFLICT_FLAGS = ["--include-keyword-conflict", "--include-constraint-conflict"]
MAX_PASSES = 3
RETRY_WAIT_SECONDS = 60
CELL_TIMEOUT = None    # seconds per cell via --cell-timeout-seconds; None = control_experiment.py default (1500)


def preflight_guards(datasets):
    """Refuse to start a paper run that cannot produce a clean, auditable result. Cheap static checks only."""
    import ground_truth as gt
    problems = []
    truth = gt.load_ground_truth(GROUND_TRUTH)
    for fname, _t in datasets:
        if fname not in truth:
            problems.append(f"no answer-key entry for {fname} (ground_truth.py / {GROUND_TRUTH})")
        if not Path(DATA, fname).exists():
            problems.append(f"dataset file missing: {DATA}/{fname}")
    try:
        import analyze_control_experiment as an
        if not str(an.CRITERIA_FROZEN_HASH or "").strip() and not PILOT:
            problems.append("CRITERIA_FROZEN_HASH is empty: freeze the criteria after the pilot "
                            "(python analyze_control_experiment.py --print-criteria-hash)")
        elif str(an.CRITERIA_FROZEN_HASH or "").strip() and not an.criteria_fingerprint().startswith(
                str(an.CRITERIA_FROZEN_HASH).strip().lower()):
            problems.append("criteria edited after freeze (hash mismatch)")
    except Exception as e:  # noqa: BLE001
        problems.append(f"cannot import analyze_control_experiment: {e}")
    if not (os.getenv("NVIDIA_API_KEY") or os.getenv("NVIDIA_API_KEYS")):
        problems.append("no NVIDIA key in the environment / .env")
    return problems


def prefix():
    if ALT_MODEL:
        return f"{RESULT_DIR}/res_v2_alt_"
    if PILOT:
        return f"{RESULT_DIR}/res_v2_pilot_"
    return f"{RESULT_DIR}/res_v2_quick_" if QUICK else f"{RESULT_DIR}/res_v2_full_"


def out_file(fname=None):
    """One results CSV per dataset: <prefix><dataset stem>.csv. No argument -> derived combined file (analysis only)."""
    return prefix() + (Path(fname).stem if fname else "combined") + ".csv"


def migrate_legacy():
    return  # disabled: results are now one file per dataset
    """One-time: fold old per-dataset res_v2_*_<dataset>.csv files into the single results file and move the
    originals (plus backups) into old_runs/. Never deletes anything; existing single-file rows win on duplicates."""
    import csv
    import shutil
    single = Path(out_file())
    old = [Path(f) for f in sorted(glob.glob(prefix() + "*.csv")) if Path(f).name != single.name]
    if not old:
        return
    real = [f for f in old if "backup" not in f.name and "prepurge" not in f.name]
    fields, rows, seen = [], [], set()

    def key(r):
        return (r.get("dataset") or "", r.get("condition") or "", r.get("decision_mode") or "",
                r.get("supervisor_model") or "", str(r.get("repeat_idx") or ""))

    for f in ([single] if single.exists() else []) + real:
        with f.open(newline="", encoding="utf-8") as fh:
            rd = csv.DictReader(fh)
            for h in rd.fieldnames or []:
                if h not in fields:
                    fields.append(h)
            for r in rd:
                if key(r) not in seen:
                    seen.add(key(r))
                    rows.append(r)
    if real:
        with single.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, restval="", extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    Path("old_runs").mkdir(exist_ok=True)
    for f in old:
        shutil.move(str(f), str(Path("old_runs") / f.name))
    print(f"[migrate] {len(real)} per-dataset file(s) -> {single.name} ({len(rows)} rows); originals moved to old_runs/")


def n_conditions():
    if WORDING:
        # check_run expects n_conditions x 3 modes x repeats cells. After --wording each file holds
        # 4 base conditions x 3 modes + (6 paraphrase + 3 adversarial + 3 keyword-conflict + 3 constraint-conflict)
        # wording conditions x 2 modes (llm,deterministic) = 12 + 30 = 42 (condition,mode) pairs
        # = 14 "condition-equivalents" x 3 modes, so 14 makes the audit's expected count exact.
        wording = N_PARAPHRASE + N_ADVERSARIAL + N_KW_CONFLICT + N_CONSTRAINT_CONFLICT
        assert (2 * wording) % 3 == 0, "wording condition count must keep the audit's cells divisible by 3 modes"
        return N_BASE_CONDITIONS + (2 * wording) // 3
    return N_BASE_CONDITIONS + (0 if QUICK else N_PARAPHRASE)


def n_repeats():
    if PILOT:
        return REPEATS_PILOT
    return REPEATS_QUICK if QUICK else REPEATS_FULL


def expected_by_mode():
    """Exact (mode -> conditions) design, derived from control_experiment.py so it cannot drift from what is run."""
    import control_experiment as ce
    base = list(ce.CONDITIONS)                                   # baseline, simplicity, accuracy, recall
    wording = (list(ce.PARAPHRASE_CONDITIONS) + list(ce.ADVERSARIAL_CONDITIONS)
               + list(ce.KEYWORD_CONFLICT_CONDITIONS) + list(ce.CONSTRAINT_CONFLICT_CONDITIONS))
    if ALT_MODEL:
        return {"llm": base + wording}
    if WORDING:
        return {"llm": base + wording, "deterministic": base + wording, "random": base}
    extra = [] if QUICK else list(ce.PARAPHRASE_CONDITIONS)
    return {m: base + extra for m in ("llm", "deterministic", "random")}


def exp_cmd(fname, target):
    out = out_file(fname)
    if ALT_MODEL:
        modes, extra = "llm", ["--include-paraphrase", "--include-adversarial", *CONFLICT_FLAGS, "--supervisor-models", ALT_MODEL]
    elif WORDING:
        modes, extra = "llm,deterministic", ["--include-paraphrase", "--include-adversarial", *CONFLICT_FLAGS]
    else:
        modes, extra = "llm,deterministic,random", ([] if QUICK else ["--include-paraphrase"])
    return [
        PY, "control_experiment.py",
        "--datasets", f"{DATA}/{fname}",
        "--target-column-map", f"{fname}={target}",
        "--decision-modes", modes,
        *extra,
        "--repeats", str(n_repeats()),
        "--seed-per-repeat",
        "--tuning-profile", "fast",
        "--goal-scoping", "on",
        "--max-workers", "1",
        "--ground-truth", GROUND_TRUTH,
        "--retry-failed",
        *(["--cell-timeout-seconds", str(CELL_TIMEOUT)] if CELL_TIMEOUT else []),
        "--out", out,
    ]


def keep_awake():
    """Windows: stop sleep/screen-off while this script runs (does NOT prevent overheating shutdowns)."""
    if os.name != "nt":
        return
    try:
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
        print("[power] sleep blocked while this run is active")
    except Exception as e:
        print(f"[power] could not block sleep: {e}")


def allow_sleep():
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        except Exception:
            pass


def merge_and_analyze(datasets, force=False):
    import csv
    tag = "pilot" if PILOT else ("quick" if QUICK else "full")
    summary, comb_rows, comb_fields, dirty = [], [], [], False
    for f in datasets:
        p = Path(out_file(f))
        if not p.exists():
            summary.append({"dataset": f, "status": "MISSING", "fixable": "", "blocking": "", "rows": 0, "file": str(p)})
            dirty = True
            continue
        au = check_run.audit([str(p)], n_conditions(), n_repeats(), GROUND_TRUTH, purge=False,
                             datasets=[f], expected_by_mode=expected_by_mode())
        Path(RESULT_DIR, f"audit_{tag}_{Path(f).stem}.txt").write_text(au["text"], encoding="utf-8")
        print(au["text"])
        ok = not (au["fixable"] or au["blocking"])
        dirty |= not ok
        hdr, rows = check_run._read(p)
        rows = [r for r in rows if (r.get("dataset") or "").strip() == f]
        for h in hdr:
            if h not in comb_fields:
                comb_fields.append(h)
        comb_rows += rows
        summary.append({"dataset": f, "status": "CLEAN" if ok else "NOT CLEAN", "fixable": au["fixable"],
                        "blocking": au["blocking"], "rows": len(rows), "file": str(p)})
    sp = Path(RESULT_DIR, f"audit_summary_{tag}.csv")
    with sp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "status", "fixable", "blocking", "rows", "file"])
        w.writeheader(); w.writerows(summary)
    print("\n".join(f"{x['dataset']:28s} {x['status']}" for x in summary))
    if dirty and not force:
        print(f"\n[STOP] not every dataset is CLEAN -> analysis NOT run (see {sp}). Re-run the same command.")
        return 3
    single = out_file()
    with Path(single).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=comb_fields, restval="", extrasaction="ignore")
        w.writeheader(); w.writerows(comb_rows)
    cmd = [PY, "analyze_control_experiment.py", "--csv", single,
           "--exclude-clones", "--exclude-degenerate", "--aggregate-repeats"]
    try:
        import statsmodels  # noqa: F401
    except ImportError:
        print("[hint] statsmodels missing -> skipping ANOVA/Tukey check. Install: pip install statsmodels")
        cmd.append("--skip-parametric-check")
    labels = sorted(glob.glob("wording_labels*.csv"))
    if labels:
        cmd += ["--wording-labels", *labels]
        print(f"[wording] using rater sheets: {labels}")
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    Path(RESULT_DIR, f"analysis_{tag}.txt").write_text(p.stdout + ("\n" + p.stderr if p.stderr else ""), encoding="utf-8")
    print(p.stdout)
    if p.stderr:
        print(p.stderr, file=sys.stderr)
    print(f"[saved] per-dataset files {prefix()}<dataset>.csv, {single}, {sp}")
    return p.returncode


def run_gate():
    """--gate: readiness % (7 evidence checks) + claim verdicts, computed from the files; nothing is hardcoded."""
    import csv
    import statistics as st
    from collections import defaultdict
    tag = "pilot" if PILOT else ("quick" if QUICK else "full")

    def rd(p):
        with open(p, newline="", encoding="utf-8-sig") as fh:
            return list(csv.DictReader(fh))

    def fl(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    def kappa(a, b):
        n = len(a)
        po = sum(x == y for x, y in zip(a, b)) / n
        pe = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
        return 1.0 if pe == 1 else (po - pe) / (1 - pe)

    L, checks = [], []

    def chk(name, ok, detail):
        checks.append(ok)
        L.append(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    need = [f"{RESULT_DIR}/audit_summary_{tag}.csv", "decision_alignment_report.csv",
            "paraphrase_decision_consistency.csv", "wording_labels_rater1.csv", "wording_labels_rater2.csv"]
    gone = [p for p in need if not Path(p).exists()]
    if gone:
        print(f"[gate] missing: {gone} -> run the experiment (and analysis) first")
        return 1
    au = rd(need[0])
    clean = {r["dataset"] for r in au if r["status"] == "CLEAN"}
    chk("audits CLEAN on >=3 datasets", len(clean) >= 3, f"{len(clean)} of {len(au)}: {sorted(clean)}")
    dar = [r for r in rd(need[1]) if r["dataset"] in clean]
    modes = defaultdict(set)
    for r in dar:
        modes[r["dataset"]].add(r["decision_mode"])
    full = [d for d, m in modes.items() if {"llm", "deterministic", "random"} <= m]
    chk("llm+deterministic+random on >=3 datasets", len(full) >= 3, f"{len(full)}: {sorted(full)}")
    byw = defaultdict(list)
    for r in dar:
        if (fl(r["n_decisions_checked"]) or 0) > 0 and fl(r["decision_alignment_rate"]) is not None:
            byw[(r["dataset"], r["decision_mode"], r["wording"])].append(fl(r["decision_alignment_rate"]))
    special = ("kwconflict", "constraint")
    plain = {d for (d, m, w) in byw if m == "llm" and not w.startswith(special)}
    chk("llm DAR scored on >=3 datasets", len(plain) >= 3, f"{len(plain)} datasets")
    kw = {d for (d, m, w) in byw if m == "llm" and w.startswith("kwconflict")}
    chk("kwconflict llm cells scored on >=3 datasets", len(kw) >= 3, f"{len(kw)} datasets")
    l1 = {r["wording_id"]: (r.get("label") or "").strip() for r in rd(need[3])}
    l2 = {r["wording_id"]: (r.get("label") or "").strip() for r in rd(need[4])}
    ids = sorted(l1)
    done = bool(ids) and all(l1[i] and l2.get(i) for i in ids)
    chk("both rater sheets fully labelled", done,
        f"{sum(bool(l1[i]) for i in ids)}/{len(ids)} and {sum(bool(l2.get(i)) for i in ids)}/{len(ids)}")
    k = kappa([l1[i] for i in ids], [l2[i] for i in ids]) if done else None
    chk("Cohen's kappa >= 0.60", k is not None and k >= 0.6, "n/a (unlabelled)" if k is None else f"{k:.2f}")
    pr = [r for r in rd(need[2]) if r["dataset"] in clean and fl(r["pdc"]) is not None]
    pdc_ds = {r["dataset"] for r in pr}
    chk("PDC computed on >=3 datasets", len(pdc_ds) >= 3, f"{len(pdc_ds)} datasets")
    L.append(f"\nREADINESS: {round(100 * sum(checks) / len(checks))}%  ({sum(checks)}/{len(checks)} checks)\n")

    def per_ds(mode):
        o = defaultdict(list)
        for (d, m, w), v in byw.items():
            if m == mode and not w.startswith(special):
                o[d] += v
        return {d: st.mean(v) for d, v in o.items()}
    llm, rnd = per_ds("llm"), per_ds("random")
    both = set(llm) & set(rnd)
    L.append("CLAIM VERDICTS (need >=3 datasets)")
    L.append(f"  LLM mean DAR: { {d: round(v, 2) for d, v in llm.items()} }")
    L.append(f"  deterministic: { {d: round(v, 2) for d, v in per_ds('deterministic').items()} }  random: { {d: round(v, 2) for d, v in rnd.items()} }")

    def verdict(name, ok):
        L.append(f"  [{'SUPPORTED' if ok else 'NOT SUPPORTED'}] {name}")
    verdict("decision alignment is low (LLM mean DAR < 0.5 on a majority of >=3 datasets)",
            len(llm) >= 3 and sum(v < 0.5 for v in llm.values()) > len(llm) / 2)
    verdict("LLM alignment beats random (majority of >=3 datasets)",
            len(both) >= 3 and sum(llm[d] > rnd[d] for d in both) > len(both) / 2)
    verdict("wording-robust (mean PDC >= 0.90 on >=3 datasets)",
            len(pdc_ds) >= 3 and st.mean(fl(r["pdc"]) for r in pr) >= 0.9)
    drops = []
    for (d, m, w), v in byw.items():
        if m == "llm" and w.startswith("kwconflict_"):
            base = byw.get((d, "llm", w.split("_", 1)[1]))
            if base:
                drops.append(st.mean(base) - st.mean(v))
    verdict("pattern-matching (DAR falls >=0.20 under keyword-conflict wording on a majority of dataset/goal pairs)",
            len(kw) >= 3 and bool(drops) and sum(x >= 0.2 for x in drops) > len(drops) / 2)
    L.append("  Report a claim only if SUPPORTED. If pattern-matching is NOT SUPPORTED, drop that framing.")
    txt = "\n".join(L)
    print(txt)
    Path(RESULT_DIR, f"claim_gate_{tag}.txt").write_text(txt, encoding="utf-8")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--force-analyze", action="store_true", help="analyze even if the audit is not clean")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and exit")
    ap.add_argument("--quick", action="store_true", help=f"{REPEATS_QUICK} repeats, no paraphrase conditions")
    ap.add_argument("--only", default=None, help="comma-separated dataset filenames")
    ap.add_argument("--pilot", action="store_true",
                    help="run PILOT_DATASETS (not in the paper set) into result/res_v2_pilot_all.csv, full protocol")
    ap.add_argument("--wording", action="store_true",
                    help="add paraphrase + adversarial + keyword-conflict + constraint-conflict goal conditions "
                         "(llm,deterministic) to the existing quick files")
    ap.add_argument("--alt-model", default=None,
                    help="NIM model id from a DIFFERENT family than the supervisor; llm mode only -> res_v2_alt_*.csv")
    ap.add_argument("--gate", action="store_true",
                    help="after a run+analysis: readiness %% and claim verdicts -> result/claim_gate_<tag>.txt")
    ap.add_argument("--cell-timeout-seconds", type=float, default=None,
                    help="hard wall-clock limit per cell (default: control_experiment.py's 1500s). "
                         "Use e.g. 5400 for large datasets such as california_housing / bank_marketing.")
    a = ap.parse_args()
    global QUICK, WORDING, ALT_MODEL, PILOT, CELL_TIMEOUT
    QUICK = a.quick or a.wording or bool(a.alt_model)   # the wording/alt runs build on the quick protocol (5 repeats)
    WORDING = a.wording and not a.alt_model
    ALT_MODEL = a.alt_model
    PILOT = a.pilot and not a.alt_model and not a.wording
    CELL_TIMEOUT = a.cell_timeout_seconds
    Path(RESULT_DIR).mkdir(exist_ok=True)

    # lighter CPU load unless the user already chose a value
    os.environ.setdefault("AUTOML_CPU_CAP", "2")

    pool = PILOT_DATASETS if PILOT else DATASETS
    todo = pool
    if a.only:
        keep = {x.strip() for x in a.only.split(",")}
        unknown = keep - {d[0] for d in pool}
        if unknown:
            sys.exit(f"unknown dataset(s) in --only: {sorted(unknown)}; valid: {[d[0] for d in pool]}")
        todo = [d for d in pool if d[0] in keep]

    if a.gate:
        sys.exit(run_gate())

    if a.merge_only:
        if ALT_MODEL:
            sys.exit("--merge-only does not apply to --alt-model; analyze res_v2_alt_all.csv separately")
        migrate_legacy()
        sys.exit(merge_and_analyze([f for f, _ in todo], a.force_analyze))

    _problems = preflight_guards(todo)
    if _problems:
        print("\n[GUARD] this run cannot produce a clean paper result yet:")
        for _p in _problems:
            print("   - " + _p)
        if not a.dry_run:
            sys.exit("Fix the items above (or use --dry-run to just print commands).")

    if a.parallel:
        print("[warn] --parallel ignored: all datasets now write to ONE results file, so they run one after another.")
        a.parallel = False

    missing = [f for f, _ in todo if not (HERE / DATA / f).exists()]
    if missing:
        sys.exit(f"missing dataset file(s) in {HERE / DATA}: {missing}")

    if a.dry_run:
        for f, t in todo:
            print(" ".join(exp_cmd(f, t)))
        return

    migrate_legacy()
    keep_awake()
    try:
        if not a.skip_preflight:
            rc = subprocess.call([PY, "preflight_check.py",
                                  "--datasets", ",".join(f"{DATA}/{f}" for f, _ in todo),
                                  "--target-column-map", ",".join(f"{f}={t}" for f, t in todo),
                                  "--ground-truth", GROUND_TRUTH, "--decision-modes", "llm"])
            if rc != 0:
                print("\npreflight FAILED - fix that first (usually a dead/unlisted NIM model id in .env).")
                sys.exit(rc)

        def run_dataset(f, t):
            """Run -> audit -> (purge llm fallbacks) -> re-run, until clean or MAX_PASSES."""
            res = None
            if ALT_MODEL:   # llm-only file: the 3-mode audit does not apply; just drop fallback rows and re-run once
                for attempt in (1, 2):
                    print(f"\n===== {f}  [alt model {ALT_MODEL}] pass {attempt}/2 =====", flush=True)
                    subprocess.call(exp_cmd(f, t))
                    p = Path(out_file(f))
                    n = check_run._purge(p, [f]) if p.exists() else 0
                    if not n:
                        break
                    print(f"[alt] purged {n} fallback row(s); re-running them", flush=True)
                return {"fixable": 0, "blocking": 0, "text": ""}
            for attempt in range(1, MAX_PASSES + 1):
                print(f"\n===== {f}  (pass {attempt}/{MAX_PASSES}) =====", flush=True)
                subprocess.call(exp_cmd(f, t))          # a crash here is caught by the audit below
                res = check_run.audit([out_file(f)], n_conditions(), n_repeats(), GROUND_TRUTH, purge=True,
                                      datasets=[f], expected_by_mode=expected_by_mode())
                print(res["text"], flush=True)
                if res["fixable"] == 0:
                    break
                if attempt < MAX_PASSES:
                    print(f"[retry] {res['fixable']} cell(s) to redo; waiting {RETRY_WAIT_SECONDS}s "
                          "(lets rate limits / network recover)", flush=True)
                    time.sleep(RETRY_WAIT_SECONDS)
            return res

        problems = []
        if a.parallel:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=len(todo)) as ex:
                results = list(ex.map(lambda ft: run_dataset(*ft), todo))
        else:
            results = [run_dataset(f, t) for f, t in todo]
        if not ALT_MODEL:
            # a later dataset's --retry-failed pass can drop an earlier dataset's failed rows from the shared file,
            # so sweep once more and re-run any dataset that is no longer complete
            for sweep in range(2):
                bad = []
                for f, t in todo:
                    r = check_run.audit([out_file(f)], n_conditions(), n_repeats(), GROUND_TRUTH, purge=True,
                                        datasets=[f], expected_by_mode=expected_by_mode())
                    if r["fixable"]:
                        bad.append((f, t))
                if not bad:
                    break
                print(f"\n[sweep {sweep + 1}] re-running incomplete dataset(s): {[f for f, _ in bad]}", flush=True)
                time.sleep(RETRY_WAIT_SECONDS)
                for f, t in bad:
                    run_dataset(f, t)
            results = [check_run.audit([out_file(f)], n_conditions(), n_repeats(), GROUND_TRUTH, purge=False,
                                       datasets=[f], expected_by_mode=expected_by_mode())
                       for f, _ in todo]
        for (f, _), r in zip(todo, results):
            if r and (r["fixable"] or r["blocking"]):
                problems.append(f)
        if problems:
            print(f"\n[warn] datasets still not clean after {MAX_PASSES} passes: {problems}. "
                  "Re-run the same command to try again.")
        if ALT_MODEL:
            print(f"\n[alt] done. Files: {prefix()}<dataset>.csv - send it for analysis (not merged into the main file).")
            sys.exit(0)
        sys.exit(merge_and_analyze([f for f, _ in todo], a.force_analyze))
    finally:
        allow_sleep()


if __name__ == "__main__":
    main()