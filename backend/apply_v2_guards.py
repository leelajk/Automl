"""
apply_v2_guards.py - patches workflow.py and model_recommender.py in place (writes <file>.bak_prev2 first).

    python apply_v2_guards.py --backend-dir path/to/backend

What it adds
  workflow.py (pipeline behaviour; OFF unless AUTOML_V2_GUARDS=true, so v1 stays reproducible)
    1. _enforce_task_matches_target(): if the supervisor's task family (regression vs classification) contradicts
       the target column's dtype/cardinality, correct it and log a hard_correction. Never touches manual mode.
    2. maybe_oversample() / _oversampled_fold_splits(): skip oversampling when the "classes" are really a continuous
       target (> AUTOML_MAX_OVERSAMPLE_CLASSES, default 50) or when it would multiply the rows by more than
       AUTOML_MAX_OVERSAMPLE_ROW_FACTOR (default 5). This is what produced the 2.88M-row OOM.
  model_recommender.py (report text only; always on, cannot change metrics)
    3. _narrative_contradicts_facts(): the scaling / categorical-encoding / imputation checks no longer reject a
       sentence when the ground-truth text handed to the writer already states that step.

Re-running is safe: already-patched files are skipped.
"""
import argparse
import shutil
import sys
from pathlib import Path


def sub(text, old, new, label):
    nl = "\r\n" if "\r\n" in text else "\n"
    old, new = old.replace("\n", nl), new.replace("\n", nl)
    if text.count(old) != 1:
        sys.exit(f"[FAIL] {label}: anchor found {text.count(old)}x (expected 1). File differs from the version I read; nothing written.")
    return text.replace(old, new)


# ───────────────────────── workflow.py ─────────────────────────
W_FLAGS_OLD = "MAX_TARGET_CLASSES = 30          # a categorical label with more classes is not a usable label\n"
W_FLAGS_NEW = W_FLAGS_OLD + '''
# ── v2 guards (OFF by default so v1 results stay reproducible) ──────────────
V2_GUARDS = os.getenv("AUTOML_V2_GUARDS", "false").strip().lower() in {"1", "true", "yes", "on"}
MAX_OVERSAMPLE_CLASSES = int(os.getenv("AUTOML_MAX_OVERSAMPLE_CLASSES", "50"))
MAX_OVERSAMPLE_ROW_FACTOR = float(os.getenv("AUTOML_MAX_OVERSAMPLE_ROW_FACTOR", "5"))


def _oversample_is_unsafe(n_classes: int, majority_n: int, n_rows: int) -> bool:
    """True when 'oversample' would be nonsense: the labels are really a continuous target, or the
    topped-up data would be many times larger than the original."""
    if not V2_GUARDS:
        return False
    return n_classes > MAX_OVERSAMPLE_CLASSES or (majority_n * n_classes) > MAX_OVERSAMPLE_ROW_FACTOR * max(n_rows, 1)
'''

W_ENFORCE_OLD = "def detect_target_node(state: AutoMLState) -> AutoMLState:\n"
W_ENFORCE_NEW = '''def _enforce_task_matches_target(state: AutoMLState) -> None:
    """v2 guard: the LLM proposes a task, but a regression-vs-classification contradiction with the target's
    own dtype is objectively wrong (e.g. binary_classification on a continuous numeric target). Correct it and
    log a hard_correction so the report and the audit trail show it. Manual mode is never touched."""
    if not V2_GUARDS or state.get("mode") == "manual":
        return
    task = state.get("selected_task")
    target = state.get("target_column")
    df = state.get("dataframe")
    if task not in {"regression", "binary_classification", "multiclass_classification"}:
        return
    if df is None or not target or target not in df.columns:
        return
    expected = _task_for_target(df, target)
    if _task_is_regression(task) == _task_is_regression(expected):
        return  # same family; leave binary-vs-multiclass to the existing logic
    _record_hard_correction(
        state, field="selected_task", was=task, now=expected,
        reason=(f"target '{target}' is a {expected.replace('_', ' ')} column; the proposed task '{task}' "
                f"cannot be fitted to it"),
    )
    state["selected_task"] = expected
    decision = state.get("supervisor_decision") or {}
    decision["final_selected_task"] = expected
    decision["suggested_task"] = expected
    decision["metrics"] = list(_DEFAULT_METRICS_BY_TASK.get(expected, decision.get("metrics", [])))
    if expected == "regression":
        decision["imbalance_handling"] = "none"
        state["imbalance_handling"] = "none"
    state["supervisor_decision"] = decision


def detect_target_node(state: AutoMLState) -> AutoMLState:
'''

W_CALL_OLD = '''    else:
        _apply_target_task_hard_correction(state)

    return state
'''
W_CALL_NEW = '''    else:
        _apply_target_task_hard_correction(state)
        _enforce_task_matches_target(state)

    return state
'''

W_OVS_OLD = '''        majority_n = int(counts.max())
        frames_X = [X_df]
'''
W_OVS_NEW = '''        majority_n = int(counts.max())
        if _oversample_is_unsafe(len(counts), majority_n, len(y_series)):
            return X, y
        frames_X = [X_df]
'''

W_FOLD_OLD = '''        majority_n = int(counts.max()) if len(counts) else 0
        extra = []
'''
W_FOLD_NEW = '''        majority_n = int(counts.max()) if len(counts) else 0
        if _oversample_is_unsafe(len(labels), majority_n, len(train_idx)):
            splits.append((train_idx, np.asarray(test_idx)))
            continue
        extra = []
'''

# ───────────────────── model_recommender.py ─────────────────────
M_SIG_OLD = '''    run_facts: Optional[Dict[str, Any]] = None,
    best_model_name: Optional[str] = None,
) -> Optional[str]:
    """Return a short reason if the LLM narrative claims something the run did not do.
'''
M_SIG_NEW = '''    run_facts: Optional[Dict[str, Any]] = None,
    best_model_name: Optional[str] = None,
    ground_truth: str = "",
) -> Optional[str]:
    """Return a short reason if the LLM narrative claims something the run did not do.

    ground_truth: the text the writer was given. For the plan-restating labels below (scaling / encoding /
    imputation) a sentence that merely repeats a step the ground truth itself states is not an invention.
'''

M_LOOP_OLD = '''        for label, pattern, actually_true in checks:
            if pattern.search(sentence) and not actually_true:
                return label
    return None
'''
M_LOOP_NEW = '''        for label, pattern, actually_true in checks:
            if pattern.search(sentence) and not actually_true:
                if label in _RESTATABLE_LABELS and ground_truth and pattern.search(ground_truth):
                    continue
                return label
    return None
'''

M_CONST_OLD = "def _narrative_contradicts_facts(\n"
M_CONST_NEW = '''_RESTATABLE_LABELS = {"claims scaling", "claims categorical encoding", "claims missing-value imputation"}


def _narrative_contradicts_facts(
'''

M_CALL_OLD = '''                run_facts=run_facts,
                best_model_name=best_model_name,
            )
            if contradiction:
'''
M_CALL_NEW = '''                run_facts=run_facts,
                best_model_name=best_model_name,
                ground_truth=heuristic_text + (f"\\n{always_block}" if always_block else ""),
            )
            if contradiction:
'''


def patch(path, edits, marker):
    text = path.read_bytes().decode("utf-8")
    if marker in text:
        print(f"[skip] {path.name}: already patched")
        return
    for old, new, label in edits:
        text = sub(text, old, new, label)
    shutil.copy2(path, path.with_name(path.name + ".bak_prev2"))
    path.write_bytes(text.encode("utf-8"))
    print(f"[ok]   {path.name}: {len(edits)} edit(s) applied (backup: {path.name}.bak_prev2)")


ap = argparse.ArgumentParser()
ap.add_argument("--backend-dir", default=".")
a = ap.parse_args()
d = Path(a.backend_dir)

patch(d / "workflow.py", [
    (W_FLAGS_OLD, W_FLAGS_NEW, "workflow flags"),
    (W_ENFORCE_OLD, W_ENFORCE_NEW, "workflow enforce fn"),
    (W_CALL_OLD, W_CALL_NEW, "workflow call site"),
    (W_OVS_OLD, W_OVS_NEW, "maybe_oversample guard"),
    (W_FOLD_OLD, W_FOLD_NEW, "oversampled folds guard"),
], marker="def _enforce_task_matches_target")

patch(d / "model_recommender.py", [
    (M_CONST_OLD, M_CONST_NEW, "validator const"),
    (M_SIG_OLD, M_SIG_NEW, "validator signature"),
    (M_LOOP_OLD, M_LOOP_NEW, "validator loop"),
    (M_CALL_OLD, M_CALL_NEW, "validator call site"),
], marker="_RESTATABLE_LABELS")