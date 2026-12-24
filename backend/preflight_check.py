
"""
preflight_check.py - complete preflight validation for the AutoML experiment.

This combines:
    1. Dataset preflight checks
       - ingest
       - schema validation
       - profiling
       - task inference
       - target detection
       - preprocessing / leakage guard

    2. Ground-truth parity check
       - verifies that helper functions duplicated in ground_truth.py
         have not drifted from graph/workflow.py

The script STOPS before model training.

It checks:
    - target selection
    - task selection
    - target resolution method
    - primary metric
    - dropped/leaky features
    - supervisor errors
    - helper-function parity
    - configured NVIDIA NIM models (when LLM mode is used)

Pinned-target check:
    python preflight_check.py \
        --dataset-dir ./data \
        --ground-truth ground_truth.json

Blind target-detection experiment:
    python preflight_check.py \
        --dataset-dir ./data \
        --ground-truth ground_truth.json \
        --blind \
        --decision-modes deterministic,llm

Run only parity check:
    python preflight_check.py --parity-only

Exit code:
    0 = everything passed
    1 = something failed
"""

from __future__ import annotations

import argparse
import ast
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path


# ---------------------------------------------------------------------------
# INTEGRITY SWITCHES
# ---------------------------------------------------------------------------
# Same integrity switches used by control_experiment.py.
# Fallback is OFF so an LLM failure is reported as a failure rather than
# silently switching to a deterministic path.

os.environ["AUTOML_TRAINING_PLAN_CACHE"] = "0"
os.environ["AUTOML_SUPERVISOR_FALLBACK"] = "0"


# ---------------------------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------------------------

import pandas as pd

from config import (
    AUTOML_REPORT_MODEL,
    AUTOML_SUPERVISOR_MODEL,
    AUTOML_SUPERVISOR_MODEL_ALT,
    AUTOML_TRAINING_MODEL,
    NVIDIA_API_KEY,
    NVIDIA_BASE_URL,
    PRIMARY_METRIC_BY_TASK,
)

from graph.state import make_initial_state

from graph.workflow import (
    choose_preprocessing_node,
    detect_target_node,
    infer_task_type_node,
    ingest_data_node,
    profile_data_node,
    validate_schema_node,
)

import ground_truth as gt_mod


# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

NODES = [
    ("ingest_data", ingest_data_node),
    ("validate_schema", validate_schema_node),
    ("profile_data", profile_data_node),
    ("infer_task_type", infer_task_type_node),
    ("detect_target", detect_target_node),

    # IMPORTANT:
    # Leakage guard lives inside choose_preprocessing_node.
    ("choose_preprocessing", choose_preprocessing_node),
]

EXTS = {
    ".csv",
    ".parquet",
    ".xlsx",
    ".xls",
    ".json",
}


# ---------------------------------------------------------------------------
# PARITY CHECK
# ---------------------------------------------------------------------------

PARITY_FUNCS = [
    "_task_for_target",
    "find_leaky_columns",
    "leakage_columns_to_drop",
    "detect_id_like_columns",
    "_row_group_ids",
    "group_aware_train_test_split",
]


def _load_function_sources(path: str) -> dict[str, str]:
    """
    Extract function source code from a Python file using AST.

    Only top-level function definitions are compared.
    """

    with open(path, encoding="utf-8") as f:
        src = f.read()

    tree = ast.parse(src)

    functions = {}

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            source = ast.get_source_segment(src, node)

            if source is not None:
                functions[node.name] = source.replace("\r", "")

    return functions


def run_parity_check(
    workflow_path: str = "graph/workflow.py",
    ground_truth_path: str = "ground_truth.py",
) -> bool:
    """
    Verify that helper functions duplicated in ground_truth.py are identical
    to their versions in graph/workflow.py.

    Returns:
        True  -> parity check passed
        False -> drift detected
    """

    print("\n" + "=" * 100)
    print("HELPER PARITY CHECK")
    print("=" * 100)

    try:
        workflow_funcs = _load_function_sources(workflow_path)
        ground_truth_funcs = _load_function_sources(ground_truth_path)

    except Exception as exc:
        print(
            f"\n[!] Could not perform parity check: "
            f"{type(exc).__name__}: {exc}"
        )
        return False

    bad = []

    for func_name in PARITY_FUNCS:

        workflow_func = workflow_funcs.get(func_name)
        ground_truth_func = ground_truth_funcs.get(func_name)

        if workflow_func is None:
            bad.append(func_name)

            print(
                f"  [DRIFT] {func_name} "
                f"(missing from {workflow_path})"
            )

        elif ground_truth_func is None:
            bad.append(func_name)

            print(
                f"  [DRIFT] {func_name} "
                f"(missing from {ground_truth_path})"
            )

        elif workflow_func != ground_truth_func:
            bad.append(func_name)

            print(
                f"  [DRIFT] {func_name}"
            )

        else:
            print(
                f"  [ ok  ] {func_name}"
            )

    if bad:

        print(
            f"\n[!] {len(bad)} helper(s) differ between "
            f"{workflow_path} and {ground_truth_path}."
        )

        print(
            "[!] Re-sync the helper implementations before "
            "citing baseline numbers."
        )

        return False

    print(
        f"\n[OK] All {len(PARITY_FUNCS)} helper functions "
        f"match between workflow.py and ground_truth.py."
    )

    return True


# ---------------------------------------------------------------------------
# MODEL HEALTH CHECK
# ---------------------------------------------------------------------------

def check_models_live(
    roles: dict[str, str],
    timeout: int = 90,
) -> list[str]:
    """
    Ping every configured NVIDIA NIM model with a 1-token chat request.

    Detects:
        - retired model IDs
        - unavailable models
        - missing API key
        - authentication problems
        - slow/unreachable models

    Returns a list of problems.
    """

    import json
    import urllib.error
    import urllib.request

    if not NVIDIA_API_KEY:
        return [
            "NVIDIA_API_KEY is not set "
            "(check .env is being loaded)"
        ]

    problems = []
    seen = {}

    for role, model in roles.items():

        # Avoid pinging the same model multiple times.
        if model in seen:

            if seen[model]:
                problems.append(
                    f"{role}: {model} -> {seen[model]}"
                )

            continue

        body = json.dumps(
            {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": "ping",
                    }
                ],
                "max_tokens": 1,
            }
        ).encode()

        req = urllib.request.Request(
            NVIDIA_BASE_URL.rstrip("/")
            + "/chat/completions",

            data=body,

            method="POST",

            headers={
                "Authorization": f"Bearer {NVIDIA_API_KEY}",
                "Content-Type": "application/json",
            },
        )

        t0 = time.time()
        err = None

        try:

            urllib.request.urlopen(
                req,
                timeout=timeout,
            ).read()

        except urllib.error.HTTPError as exc:

            err = f"HTTP {exc.code}"

        except Exception as exc:  # noqa: BLE001

            err = f"{type(exc).__name__}: {exc}"

        seen[model] = err

        status = "FAIL" if err else " ok "

        extra = f"  {err}" if err else ""

        print(
            f"  [{status}] "
            f"{role:<14} "
            f"{model} "
            f"({time.time() - t0:.1f}s)"
            f"{extra}"
        )

        if err:
            problems.append(
                f"{role}: {model} -> {err}"
            )

    # Check whether supervisor and alternate supervisor belong
    # to the same model family.

    def model_family(model: str) -> str:
        return (
            model
            .split("/")[-1]
            .split("-")[0]
            .lower()
        )

    supervisor_family = model_family(
        roles["supervisor"]
    )

    alternate_family = model_family(
        roles["supervisor_alt"]
    )

    if supervisor_family == alternate_family:

        print(
            f"  [warn] supervisor and supervisor_alt "
            f"are the same model family "
            f"({supervisor_family}); "
            f"the cross-model ablation may not be informative."
        )

    return problems


# ---------------------------------------------------------------------------
# DATASET PREFLIGHT
# ---------------------------------------------------------------------------

def run_preflight(
    path: Path,
    hint: str | None,
    decision_mode: str,
    model: str | None,
    goal: str,
) -> dict:

    row = {
        "dataset": path.name,
        "condition": "preflight",
        "decision_mode": decision_mode,
        "supervisor_model": (
            model
            if decision_mode == "llm"
            else None
        ),
        "repeat_idx": 1,
        "pinned_target": hint,
    }

    t0 = time.time()

    try:

        run_id = str(uuid.uuid4())

        artifact_dir = (
            Path(tempfile.gettempdir())
            / "preflight"
            / run_id
        )

        state = make_initial_state(
            run_id=run_id,

            input_path=str(path),

            original_filename=path.name,

            mode="auto",

            user_goal=goal,

            target_column_hint=hint,

            artifact_dir=str(artifact_dir),

            enable_hyperparameter_tuning=False,

            decision_mode=decision_mode,

            supervisor_model_override=(
                model
                if decision_mode == "llm"
                else None
            ),

            random_seed=(
                1234
                if decision_mode == "random"
                else None
            ),
        )

        # ---------------------------------------------------------------
        # RUN REAL PIPELINE NODES
        # ---------------------------------------------------------------

        for name, node in NODES:

            state = node(state) or state

            if state.get("errors"):

                row["errors"] = (
                    f"[{name}] "
                    + " | ".join(
                        map(
                            str,
                            state["errors"],
                        )
                    )[:400]
                )

                break

        # ---------------------------------------------------------------
        # COLLECT RESULTS
        # ---------------------------------------------------------------

        task = state.get("selected_task")

        row.update(
            {
                "final_selected_task": task,

                "target_column": state.get(
                    "target_column"
                ),

                "target_resolution_method": state.get(
                    "target_resolution_method"
                ),

                "primary_metric_name": (
                    PRIMARY_METRIC_BY_TASK.get(task)
                ),

                "dropped_features": ",".join(
                    state.get(
                        "dropped_features",
                        [],
                    )
                    or []
                ),

                "hard_corrections_summary": " | ".join(
                    f"{c.get('field')}: "
                    f"{c.get('was')} -> "
                    f"{c.get('now')}"
                    for c in (
                        state.get(
                            "hard_corrections"
                        )
                        or []
                    )
                ),

                "supervisor_llm_error": state.get(
                    "supervisor_llm_error"
                ),
            }
        )

        # If the supervisor failed but did not populate
        # state["errors"], make sure the failure is still visible.

        if (
            row.get("supervisor_llm_error")
            and "errors" not in row
        ):

            row["errors"] = (
                "supervisor LLM error: "
                + str(
                    row["supervisor_llm_error"]
                )
            )

    except Exception as exc:  # noqa: BLE001

        # Never crash the complete preflight.
        # Record the failure so ground_truth scoring can handle it.

        row["errors"] = (
            f"{type(exc).__name__}: {exc}"
        )

    row["seconds"] = round(
        time.time() - t0,
        1,
    )

    return row


# ---------------------------------------------------------------------------
# DATASET DISCOVERY
# ---------------------------------------------------------------------------

def discover_datasets(args) -> list[Path]:

    if args.dataset_dir:

        datasets = sorted(
            p
            for p in Path(
                args.dataset_dir
            ).glob("*")

            if p.suffix.lower() in EXTS
        )

    elif args.datasets:

        datasets = [
            Path(p.strip())
            for p in args.datasets.split(",")
            if p.strip()
        ]

    else:

        raise SystemExit(
            "Provide --dataset-dir or --datasets"
        )

    if not datasets:

        raise SystemExit(
            "No dataset files found."
        )

    return datasets


# ---------------------------------------------------------------------------
# TARGET MAP
# ---------------------------------------------------------------------------

def load_target_map(
    target_column_map: str | None,
) -> dict[str, str]:

    target_map = {}

    if not target_column_map:
        return target_map

    for pair in target_column_map.split(","):

        if "=" not in pair:
            continue

        key, value = pair.split(
            "=",
            1,
        )

        target_map[
            key.strip()
        ] = value.strip()

    return target_map


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main() -> int:

    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=(
            argparse.RawDescriptionHelpFormatter
        ),
    )

    # ---------------------------------------------------------------
    # DATASET OPTIONS
    # ---------------------------------------------------------------

    ap.add_argument(
        "--dataset-dir",
        help="Directory containing datasets.",
    )

    ap.add_argument(
        "--datasets",
        help="Comma-separated dataset paths.",
    )

    ap.add_argument(
        "--ground-truth",
        default="ground_truth.json",
        help="Ground-truth JSON file.",
    )

    ap.add_argument(
        "--target-column-map",
        default=None,
        help=(
            "Optional 'file.csv=Col,...' override. "
            "Default: pin to ground-truth target."
        ),
    )

    ap.add_argument(
        "--blind",
        action="store_true",
        help=(
            "Do NOT pin targets. "
            "Tests automatic target detection against ground truth."
        ),
    )

    # ---------------------------------------------------------------
    # DECISION OPTIONS
    # ---------------------------------------------------------------

    ap.add_argument(
        "--decision-modes",
        default="deterministic",
        help=(
            "Comma list of llm,deterministic,random. "
            "Default: deterministic."
        ),
    )

    ap.add_argument(
        "--supervisor-model",
        default=AUTOML_SUPERVISOR_MODEL,
    )

    ap.add_argument(
        "--goal",
        default="",
        help="Optional goal text to include in the check.",
    )

    # ---------------------------------------------------------------
    # MODEL CHECK
    # ---------------------------------------------------------------

    ap.add_argument(
        "--skip-model-check",
        action="store_true",
        help=(
            "Skip the live NIM model ping. "
            "By default it runs when decision-modes include llm."
        ),
    )

    # ---------------------------------------------------------------
    # OUTPUT
    # ---------------------------------------------------------------

    ap.add_argument(
        "--out",
        default="preflight_results.csv",
        help="Output CSV file.",
    )

    # ---------------------------------------------------------------
    # PARITY OPTIONS
    # ---------------------------------------------------------------

    ap.add_argument(
        "--parity-only",
        action="store_true",
        help=(
            "Run only the helper parity check and skip "
            "dataset preflight."
        ),
    )

    ap.add_argument(
        "--workflow",
        default="graph/workflow.py",
        help="Workflow file used for parity checking.",
    )

    ap.add_argument(
        "--copy",
        default="ground_truth.py",
        help=(
            "ground_truth.py file used for parity checking."
        ),
    )

    args = ap.parse_args()

    # ----------------------------------------------------------------
    # STEP 1 — PARITY CHECK
    # ----------------------------------------------------------------

    parity_ok = run_parity_check(
        workflow_path=args.workflow,
        ground_truth_path=args.copy,
    )

    if not parity_ok:

        print(
            "\n[!] PRE-FLIGHT STOPPED."
        )

        print(
            "[!] Fix helper parity before running "
            "dataset experiments."
        )

        return 1

    # If the user only wanted parity, finish here.

    if args.parity_only:

        print(
            "\n[OK] Parity check completed successfully."
        )

        return 0

    # ----------------------------------------------------------------
    # STEP 2 — DISCOVER DATASETS
    # ----------------------------------------------------------------

    datasets = discover_datasets(args)

    # ----------------------------------------------------------------
    # STEP 3 — LOAD GROUND TRUTH
    # ----------------------------------------------------------------

    try:

        gt = gt_mod.load_ground_truth(
            args.ground_truth
        )

    except Exception as exc:

        print(
            f"\n[!] Could not load "
            f"{args.ground_truth}: "
            f"{type(exc).__name__}: {exc}"
        )

        return 1

    # ----------------------------------------------------------------
    # STEP 4 — TARGET OVERRIDES
    # ----------------------------------------------------------------

    target_map = load_target_map(
        args.target_column_map
    )

    # ----------------------------------------------------------------
    # STEP 5 — DECISION MODES
    # ----------------------------------------------------------------

    modes = [
        m.strip()
        for m in args.decision_modes.split(",")
        if m.strip()
    ]

    valid_modes = {
        "llm",
        "deterministic",
        "random",
    }

    invalid_modes = [
        m
        for m in modes
        if m not in valid_modes
    ]

    if invalid_modes:

        print(
            "\n[!] Invalid decision mode(s): "
            + ", ".join(invalid_modes)
        )

        print(
            "Allowed modes: "
            + ", ".join(sorted(valid_modes))
        )

        return 1

    # ----------------------------------------------------------------
    # STEP 6 — MODEL HEALTH CHECK
    # ----------------------------------------------------------------

    if (
        "llm" in modes
        and not args.skip_model_check
    ):

        print(
            "\n" + "=" * 100
        )

        print(
            "LIVE MODEL CHECK"
        )

        print(
            "=" * 100
        )

        print(
            "Checking configured NVIDIA NIM models..."
        )

        problems = check_models_live(
            {
                "supervisor": args.supervisor_model,

                "supervisor_alt": (
                    AUTOML_SUPERVISOR_MODEL_ALT
                ),

                "training": (
                    AUTOML_TRAINING_MODEL
                ),

                "report": (
                    AUTOML_REPORT_MODEL
                ),
            }
        )

        if problems:

            print(
                "\n[!] Model check FAILED."
            )

            print(
                "[!] Fix .env / config before "
                "launching the LLM experiment:"
            )

            for problem in problems:

                print(
                    "   -",
                    problem,
                )

            return 1

        print(
            "\n[OK] All configured models are reachable."
        )

    # ----------------------------------------------------------------
    # STEP 7 — RUN DATASET PREFLIGHT
    # ----------------------------------------------------------------

    print(
        "\n" + "=" * 100
    )

    print(
        "DATASET PRE-FLIGHT"
    )

    print(
        "=" * 100
    )

    rows = []

    for path in datasets:

        # Dataset must exist in ground truth.

        if path.name not in gt:

            print(
                f"[skip] {path.name}: "
                f"not in {args.ground_truth} "
                f"(add it to check it)"
            )

            continue

        # ------------------------------------------------------------
        # Target selection
        # ------------------------------------------------------------

        if args.blind:

            hint = None

        else:

            hint = target_map.get(
                path.name,
                gt[path.name].get(
                    "target"
                ),
            )

        # ------------------------------------------------------------
        # Run each decision mode
        # ------------------------------------------------------------

        for mode in modes:

            if args.blind:

                target_description = "blind"

            else:

                target_description = (
                    "pinned="
                    + str(hint)
                )

            print(
                f"[{path.name} | "
                f"{mode} | "
                f"{target_description}] "
                f"checking...",
                flush=True,
            )

            row = run_preflight(
                path=path,

                hint=hint,

                decision_mode=mode,

                model=args.supervisor_model,

                goal=args.goal,
            )

            rows.append(row)

    # ----------------------------------------------------------------
    # STEP 8 — ENSURE SOMETHING WAS CHECKED
    # ----------------------------------------------------------------

    if not rows:

        raise SystemExit(
            "Nothing was checked. "
            "Do the dataset file names match "
            "ground_truth.json keys?"
        )

    # ----------------------------------------------------------------
    # STEP 9 — SAVE RAW RESULTS
    # ----------------------------------------------------------------

    df = pd.DataFrame(rows)

    df.to_csv(
        args.out,
        index=False,
    )

    # ----------------------------------------------------------------
    # STEP 10 — SCORE AGAINST GROUND TRUTH
    # ----------------------------------------------------------------

    try:

        scored = gt_mod.score_frame(
            df,
            gt,
        )

    except Exception as exc:

        print(
            "\n[!] Ground-truth scoring failed:"
        )

        print(
            f"    {type(exc).__name__}: {exc}"
        )

        print(
            f"\nRaw results were still written to "
            f"{args.out}"
        )

        return 1

    # ----------------------------------------------------------------
    # STEP 11 — PRINT VERDICT
    # ----------------------------------------------------------------

    print(
        "\n" + "=" * 100
    )

    if args.blind:

        print(
            "PRE-FLIGHT VERDICT "
            "(BLIND TARGET DETECTION)"
        )

    else:

        print(
            "PRE-FLIGHT VERDICT "
            "(PINNED TARGETS)"
        )

    print(
        "=" * 100
    )

    try:

        bad = gt_mod.print_row_verdicts(
            scored
        )

    except Exception as exc:

        print(
            "\n[!] Could not print row verdicts:"
        )

        print(
            f"    {type(exc).__name__}: {exc}"
        )

        return 1

    total_seconds = df[
        "seconds"
    ].sum()

    print(
        f"\nWrote {args.out}. "
        f"Total time {total_seconds:.0f}s "
        f"for {len(df)} check(s)."
    )

    # ----------------------------------------------------------------
    # FINAL VERDICT
    # ----------------------------------------------------------------

    if bad:

        print(
            f"\n[!] {bad} check(s) FAILED."
        )

        print(
            "[!] Fix these issues before "
            "launching the long batch."
        )

        return 1

    print(
        "\n[OK] Every check matched ground truth."
    )

    print(
        "[OK] Helper parity is clean."
    )

    print(
        "[OK] Safe to launch the batch."
    )

    return 0


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    sys.exit(
        main()
    )
