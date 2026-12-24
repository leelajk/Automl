"""
check_run.py - audit a control-experiment CSV so silent problems cannot reach the paper.

What it checks (per file):
  BLOCKING  llm rows that silently used the deterministic fallback (supervisor/training LLM error or fallback note)
  BLOCKING  failed cells (errors set / no primary metric)
  BLOCKING  missing cells (fewer unique (condition, mode, repeat) than expected)
  BLOCKING  answer-key mismatches (wrong target / task / leakage column not dropped)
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


def _s(v) -> str:
    return "" if v is None else str(v).strip()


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
        shutil.copy2(path, path.with_name(f"{path.stem}.prepurge_{int(time.time())}{path.suffix}"))
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(keep)
    return n


def audit(paths, n_conditions: int, repeats: int, ground_truth: str | None = None, purge: bool = False,
          datasets=None) -> dict:
    """datasets=None: legacy one-dataset-per-file audit. datasets=[...]: the file may hold several datasets; only
    those are audited and every one of them must have n_conditions x modes x repeats cells."""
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
        failed = [r for r in rows if is_failed(r)]
        if failed:
            lines.append(f"  [BLOCK] {len(failed)} failed cell(s): "
                         + "; ".join(sorted({f"{r.get('decision_mode')}/{r.get('condition')}" for r in failed}))[:200])
            fixable += len(failed)
        have = {(_s(r.get("dataset")) if datasets is not None else "", _s(r.get("condition")),
                 _s(r.get("decision_mode")), _s(r.get("repeat_idx"))) for r in rows}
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
                lines.append(f"  [warn] rows were collected under {len(seen)} different criteria fingerprints "
                             f"({', '.join(v[:10] for v in seen)}): the acceptance criteria were edited between runs")
            if n_missing:
                lines.append(f"  [warn] {n_missing} of {len(rows)} row(s) carry no provenance (written before it was recorded)")
        elif rows:
            lines.append("  [warn] no provenance columns (criteria_hash / stimuli_hash / git_commit): this CSV predates them")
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
                scored += 1
                s = scorer(r, t)
                for k in ("target_ok", "task_ok", "leak_ok"):
                    if s.get(k) is False:
                        bad[k] += 1
            if not scored:
                lines.append("  [warn] no answer-key entry for this dataset (correctness not verified)")
            elif bad:
                lines.append(f"  [BLOCK] answer-key mismatches: {dict(bad)}")
                blocking += sum(bad.values())
            else:
                lines.append(f"  answer key: all {scored} rows correct (target / task / leakage)")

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