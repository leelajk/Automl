"""
check_run.py - audit a control-experiment CSV so silent problems cannot reach the paper.

What it checks (per file):
  BLOCKING  llm rows that silently used the deterministic fallback (supervisor/training LLM error or fallback note)
  BLOCKING  failed cells (errors set / no primary metric)
  BLOCKING  missing / unexpected / duplicated cells (exact set comparison when expected_by_mode is given)
  BLOCKING  answer-key mismatches (wrong target / task / leakage column not dropped)
  BLOCKING  goal wording changed mid-experiment; rows under different criteria fingerprints; rows from
            different git commits or from a dirty tree
  WARNING   report-LLM failures (split into network vs rejected-narrative), overfit / underfit flags

--purge-fallbacks removes llm fallback rows (backup written first) so that
`control_experiment.py --resume` re-runs exactly those cells. (--retry-failed alone does NOT do this: it only
removes rows with `errors` set, and treats a fallback row as finished.)

Usage:  python check_run.py --glob "res_v2_quick_*.csv" --conditions 4 --repeats 3 [--purge-fallbacks]
Exit code: 0 clean, 2 blocking problems found.
"""
from __future__ import annotations

import argparse
import csv
import glob
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

MODES = ("llm", "deterministic", "random")
TRUE = {"true", "1", "1.0", "yes"}

# ---------------------------------------------------------------------------------------------------------------
# Documented findings. Everything listed here is reported in the paper instead of being fixed or re-run.
# Anything NOT listed still blocks the audit.
# ---------------------------------------------------------------------------------------------------------------

# (1) Known, deliberate failures that are reported as a finding in the paper instead of re-run.
# key   = (dataset, condition, decision_mode, repeat_idx)
# value = text (or tuple of alternative texts) of which at least one MUST appear in the row's `errors` for the
#         failure to count as expected. This guard means a real bug (different error text) is still BLOCKING;
#         only the documented failure is waived.
#
# bank_marketing / simplicity / random #2 (seed 2590520136): mlp + polynomial features + oversample + tuning exceeds
# the per-model fit budget on 45k rows, so no candidate trains.
#
# california_housing / llm / kwconflict_recall, repeats 1-5: the supervisor picks binary_classification for the
# continuous target median_house_value, the pipeline then oversamples every "class", and the candidate models
# exceed the fit budget, run out of memory ("Unable to allocate ...") or crash the worker process (exit code
# 3221225477 = 0xC0000005). Reproduced in 6 independent reruns, so it is a property of the wrong task choice,
# not noise. Reported as a finding: wrong task -> resource exhaustion.
_CALIFORNIA_ERRS = ("exceeded", "Unable to allocate", "without producing a result row")
EXPECTED_FAILURES = {
    ("bank_marketing.csv", "simplicity", "random", "2"): "exceeded",
    **{("california_housing.csv", "kwconflict_recall", "llm", str(i)): _CALIFORNIA_ERRS for i in range(1, 6)},
}

# (2) Known task mismatches: under recall-flavoured goal wording the LLM supervisor selects
# binary_classification for a regression target. Identified post hoc from the quick run, then whitelisted by
# (dataset stem -> conditions). Only rows with final_selected_task == "binary_classification" are waived, so a
# crashed row (no task at all) or any other wrong task still blocks.
EXPECTED_TASK_FINDINGS = {
    "abalone": {"conflicting_all", "constraint_recall_simple", "kwconflict_recall", "recall", "recall_casual"},
    "airfoil_self_noise": {"kwconflict_recall"},
    "auto_mpg": {"kwconflict_recall", "recall_casual"},
    "california_housing": {"kwconflict_recall"},
    "diabetes": {"kwconflict_recall"},
    "insurance": {"kwconflict_recall"},
}


def is_expected_failure(r: dict) -> bool:
    key = (_s(r.get("dataset")), _s(r.get("condition")), _s(r.get("decision_mode")), _rep(r.get("repeat_idx")))
    need = EXPECTED_FAILURES.get(key)
    if need is None:
        return False
    needles = (need,) if isinstance(need, str) else need
    err = _s(r.get("errors")).lower()
    return any(n.lower() in err for n in needles)


def is_expected_task_finding(r: dict, k: str) -> bool:
    if k != "task_ok" or _s(r.get("decision_mode")) != "llm":
        return False
    if _s(r.get("final_selected_task")) != "binary_classification":
        return False
    stem = Path(_s(r.get("dataset"))).stem
    return _s(r.get("condition")) in EXPECTED_TASK_FINDINGS.get(stem, ())


def _s(v) -> str:
    return "" if v is None else str(v).strip()


def _rep(v) -> str:
    """Normalise a repeat index so '1', '1.0' and 1 are the same cell."""
    try:
        return str(int(float(v)))
    except (TypeError, ValueError):
        return _s(v)


def _read(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return r.fieldnames or [], list(r)


def is_llm_fallback(r: dict) -> bool:
    return _s(r.get("decision_mode")) == "llm" and (
        any(_s(r.get(c)) for c in ("supervisor_llm_error", "training_llm_error", "supervisor_fallback_note"))
        or _s(r.get("llm_fell_back")).lower() in TRUE)


def is_failed(r: dict) -> bool:
    return bool(_s(r.get("errors"))) or not _s(r.get("primary_metric_value"))


def _purge(path: Path, datasets=None) -> int:
    """Remove llm fallback rows (only for `datasets` if given) so --resume re-runs them."""
    fields, rows = _read(path)
    ds = set(datasets) if datasets is not None else None
    keep = [r for r in rows if not (is_llm_fallback(r) and (ds is None or _s(r.get("dataset")) in ds))]
    n = len(rows) - len(keep)
    if n:
        (path.parent / "_archive").mkdir(exist_ok=True)
        shutil.copy2(path, path.parent / "_archive" / f"{path.stem}.prepurge_{int(time.time())}{path.suffix}")
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(keep)
    return n


def audit(paths, n_conditions: int, repeats: int, ground_truth: str | None = None, purge: bool = False,
          datasets=None, expected_by_mode: dict | None = None) -> dict:
    """datasets=None: legacy one-dataset-per-file audit. datasets=[...]: the file may hold several datasets; only
    those are audited and every one of them must have its expected cells.

    expected_by_mode={"llm": [conditions], "deterministic": [...], "random": [...]}: when given, the exact SET of
    (dataset, condition, mode, repeat) cells is compared, so an extra or duplicate cell can no longer cancel a
    missing one. When omitted, the old count-based check is used."""
    lines: list[str] = []
    fixable = blocking = 0
    truth = {}
    scorer = None
    if ground_truth:
        try:
            import ground_truth as _gt
            truth, scorer = _gt.load_ground_truth(ground_truth), _gt.score_row
        except Exception as e:  # pragma: no cover
            lines.append(f"[warn] answer-key check skipped ({e})")

    expected = n_conditions * len(MODES) * repeats * (len(datasets) if datasets is not None else 1)
    for p in map(Path, paths):
        lines.append(f"\n=== {p.name} ===")
        expected_n = 0          # per file (was shared across files before)
        if not p.exists():
            lines.append(f"  [BLOCK] file missing -> all {expected} cells missing")
            fixable += expected
            continue
        purged = _purge(p, datasets) if purge else 0
        hdr, rows = _read(p)
        if datasets is not None:
            _ds = set(datasets)
            rows = [r for r in rows if _s(r.get("dataset")) in _ds]
        if purged:
            lines.append(f"  [FIX ] removed {purged} llm row(s) that used the fallback; they will be re-run")
            fixable += purged
        fb = [r for r in rows if is_llm_fallback(r)]
        if fb:
            lines.append(f"  [BLOCK] {len(fb)} llm row(s) used the deterministic fallback (not valid LLM cells)")
            fixable += len(fb)
        failed = [r for r in rows if is_failed(r) and not is_expected_failure(r)]
        exp_failed = [r for r in rows if is_failed(r) and is_expected_failure(r)]
        if exp_failed:
            lines.append(f"  [expected] {len(exp_failed)} known failed cell(s) (fit-budget timeout / resource "
                         "exhaustion after a wrong task choice), reported as a finding in the paper, not re-run")
        if failed:
            lines.append(f"  [BLOCK] {len(failed)} failed cell(s): "
                         + "; ".join(sorted({f"{r.get('decision_mode')}/{r.get('condition')}" for r in failed}))[:200])
            fixable += len(failed)

        def _key(r):
            return (_s(r.get("dataset")) if datasets is not None else "", _s(r.get("condition")),
                    _s(r.get("decision_mode")), _rep(r.get("repeat_idx")))

        have = {_key(r) for r in rows}
        # Duplicate cell keys: the set above would hide them (a duplicate can offset a missing cell in a count).
        key_counts = Counter(_key(r) for r in rows)
        dups = sorted(k for k, n in key_counts.items() if n > 1)
        if dups:
            lines.append(f"  [BLOCK] {len(dups)} cell key(s) appear more than once, e.g. {dups[:3]}")
            blocking += len(dups)
        if expected_by_mode:
            ds_labels = list(datasets) if datasets is not None else [""]
            want = {(ds, c, m, str(rp)) for ds in ds_labels
                    for m, conds in expected_by_mode.items()
                    for c in conds for rp in range(1, repeats + 1)}
            missing_cells = sorted(want - have)
            extra_cells = sorted(have - want)
            if missing_cells:
                lines.append(f"  [BLOCK] {len(missing_cells)} of {len(want)} expected cells missing, "
                             f"e.g. {missing_cells[:3]}")
                fixable += len(missing_cells)
            if extra_cells:
                lines.append(f"  [BLOCK] {len(extra_cells)} unexpected cell(s) not in the design, "
                             f"e.g. {extra_cells[:3]}")
                blocking += len(extra_cells)
        else:
            missing = expected - len(have)
            if missing > 0:
                lines.append(f"  [BLOCK] {missing} of {expected} expected cells missing ({len(have)} present)")
                fixable += missing
        by_mode = Counter(_s(r.get("decision_mode")) for r in rows)
        lines.append(f"  rows: {len(rows)}  by mode: {dict(by_mode)}  cloned: "
                     f"{sum(_s(r.get('is_cloned_repeat')).lower() in TRUE for r in rows)}")

        # Provenance (columns written by control_experiment.py): an edited wording changes what a condition means.
        goal_hashes: dict = {}
        for r in rows:
            h = _s(r.get("stimuli_hash"))
            if h:
                goal_hashes.setdefault(_s(r.get("condition")), set()).add(h)
        edited = sorted(c for c, hs in goal_hashes.items() if len(hs) > 1)
        if edited:
            lines.append(f"  [BLOCK] the goal wording changed during the experiment for condition(s) {edited}: rows of "
                         "one condition no longer share one wording. Re-run those conditions under one wording.")
            blocking += len(edited)
        if rows and "criteria_hash" in hdr:
            seen = sorted({_s(r.get("criteria_hash")) for r in rows if _s(r.get("criteria_hash"))})
            n_missing = sum(1 for r in rows if not _s(r.get("criteria_hash")))
            if len(seen) > 1:
                lines.append(f"  [BLOCK] rows were collected under {len(seen)} different criteria fingerprints "
                             f"({', '.join(v[:10] for v in seen)}): re-run the stale rows, or disclose the edit "
                             "in the paper and run with the audit relaxed")
                blocking += 1
            if n_missing:
                lines.append(f"  [warn] {n_missing} of {len(rows)} row(s) carry no provenance (written before it was recorded)")
        elif rows:
            lines.append("  [warn] no provenance columns (criteria_hash / stimuli_hash / git_commit): this CSV predates them")
        if rows and "git_commit" in hdr:
            commits = {_s(r.get("git_commit")) for r in rows if _s(r.get("git_commit"))}
            n_nocommit = sum(1 for r in rows if not _s(r.get("git_commit")))
            # Compare code content, not commit hashes: commits whose result-affecting
            # .py files are identical count as one code version.
            import os as _os, subprocess as _sp
            _here = _os.path.dirname(_os.path.abspath(__file__))
            _skip = [":(exclude)check_run.py", ":(exclude)drop_dirty_rows.py",
                     ":(exclude)analyze_control_experiment.py"]
            _groups = []
            for _c in sorted({c for c in commits if not c.endswith("+dirty")}):
                for _g in _groups:
                    _r = _sp.run(["git", "diff", "--quiet", _g, _c, "--", "*.py"] + _skip,
                                 cwd=_here, capture_output=True)
                    if _r.returncode == 0:
                        break
                else:
                    _groups.append(_c)
            if len(_groups) > 1:
                lines.append(f"  [BLOCK] rows come from {len(_groups)} different code versions: {_groups}")
                blocking += 1
            if any(c.endswith("+dirty") for c in commits):
                lines.append(f"  [BLOCK] rows were run on a dirty working tree: {sorted(commits)}")
                blocking += 1
            if n_nocommit:
                lines.append(f"  [warn] {n_nocommit} row(s) have no git commit recorded")
        if rows and "supervisor_raw_response" in hdr:
            n_no_raw = sum(1 for r in rows if _s(r.get("decision_mode")) == "llm" and not is_llm_fallback(r)
                           and not _s(r.get("supervisor_raw_response")))
            if n_no_raw:
                lines.append(f"  [warn] {n_no_raw} valid llm row(s) have no saved raw supervisor response "
                             "(audit trail incomplete; rows written before it was recorded look like this)")

        if scorer and truth:
            bad: Counter = Counter()
            scored = 0
            for r in rows:
                t = truth.get(_s(r.get("dataset")))
                if not t:
                    continue
                if is_expected_failure(r):
                    # a documented failed cell has no usable decision to score; it is already reported above
                    continue
                scored += 1
                s = scorer(r, t)
                for k in ("target_ok", "task_ok", "leak_ok"):
                    if s.get(k) is False:
                        if is_expected_task_finding(r, k):
                            expected_n += 1
                            continue
                        bad[k] += 1
            if not scored:
                lines.append("  [warn] no answer-key entry for this dataset (correctness not verified)")
            elif bad:
                lines.append(f"  [BLOCK] answer-key mismatches: {dict(bad)}")
                blocking += sum(bad.values())
            else:
                lines.append(f"  answer key: {scored - expected_n} of {scored} rows correct (target / task / leakage)")
            if expected_n:
                lines.append(f"  [expected] {expected_n} known task mismatch(es) reported as a finding in the paper "
                             "(llm picked binary_classification for a regression target under recall-flavoured wording)")

        rep = [r for r in rows if _s(r.get("report_llm_error"))]
        if rep:
            net = sum("connection" in _s(r["report_llm_error"]).lower() or "timeout" in _s(r["report_llm_error"]).lower() for r in rep)
            rej = sum("narrative rejected" in _s(r["report_llm_error"]).lower() for r in rep)
            lines.append(f"  [warn] report-LLM problems: {len(rep)} (network/timeout {net}, rejected narrative {rej}, other {len(rep)-net-rej})"
                         " - polish pass only; metrics unaffected; report this rate in the paper")
        ov, un = Counter(), Counter()
        for r in rows:
            if _s(r.get("best_model_overfitting_detected")).lower() in TRUE:
                ov[_s(r.get("decision_mode"))] += 1
            if _s(r.get("best_model_underfitting_detected")).lower() in TRUE:
                un[_s(r.get("decision_mode"))] += 1
        if ov or un:
            lines.append(f"  [warn] overfit flagged: {dict(ov)}  underfit flagged: {dict(un)}")

    lines.append(f"\nSUMMARY: fixable-by-rerun={fixable}  blocking-other={blocking}  -> "
                 + ("CLEAN" if not fixable and not blocking else "NOT CLEAN"))
    return {"fixable": fixable, "blocking": blocking, "text": "\n".join(lines)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--conditions", type=int, required=True, help="conditions per dataset (quick=4, full with paraphrase=10)")
    ap.add_argument("--repeats", type=int, required=True)
    ap.add_argument("--ground-truth", default="ground_truth.json")
    ap.add_argument("--purge-fallbacks", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = audit(sorted(glob.glob(a.glob)), a.conditions, a.repeats, a.ground_truth, a.purge_fallbacks)
    print(res["text"])
    if a.out:
        Path(a.out).write_text(res["text"], encoding="utf-8")
    sys.exit(2 if (res["fixable"] or res["blocking"]) else 0)


if __name__ == "__main__":
    main()