import math
import os
import re
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
TEMP_DIR = DATA_DIR / "temp"

for _path in (DATA_DIR, UPLOAD_DIR, ARTIFACTS_DIR, TEMP_DIR):
    _path.mkdir(parents=True, exist_ok=True)

APP_NAME = os.getenv("APP_NAME", "LLM-Supervised Unified AutoML Platform")
APP_HOST = os.getenv("APP_HOST", "127.0.0.1")
APP_PORT = int(os.getenv("APP_PORT", "5000"))
APP_DEBUG = os.getenv("APP_DEBUG", "false").lower() == "true"

# ── NVIDIA Build (NIM) — free OpenAI-compatible endpoint ─────────────────────
# Used by build_supervisor_llm(), build_report_llm(), and build_training_llm()
# in supervisor.py — all three LLM stages now run through this one provider.
# Get a free key at https://build.nvidia.com (NVIDIA Developer Program, no card).
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")

# ── Supervisor / preprocessing LLM ────────────────────────────────────────────
# NOTE: this now points at an NVIDIA NIM model id (e.g. "nvidia/nemotron-3-super-120b-a12b"),
# NOT a HuggingFace repo id. HF_TOKEN/AUTOML_SUPERVISOR_TASK are kept below, unused
# by default, only so you can roll back to build_supervisor_llm_hf() if needed.
# Default is a currently-live model (meta/llama-3.1-8b-instruct was retired 2026-08-26 -> HTTP 410, which silently
# turned every llm cell into the deterministic fallback). Always run preflight_check.py (live model ping) before a batch.
AUTOML_SUPERVISOR_MODEL = os.getenv("AUTOML_SUPERVISOR_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
AUTOML_SUPERVISOR_TEMPERATURE = float(os.getenv("AUTOML_SUPERVISOR_TEMPERATURE", "0.1"))
AUTOML_SUPERVISOR_MAX_NEW_TOKENS = int(os.getenv("AUTOML_SUPERVISOR_MAX_NEW_TOKENS", "900"))
AUTOML_SUPERVISOR_TIMEOUT = int(os.getenv("AUTOML_SUPERVISOR_TIMEOUT", "120"))

# ── Second supervisor model, for the cross-model generalization ablation ────
# Any other NVIDIA NIM chat model id works here — pick one from a different
# model family than AUTOML_SUPERVISOR_MODEL (different lab/architecture, not
# just a different size of the same family) so a match/mismatch between the
# two is actually informative. Not used unless a caller explicitly passes a
# supervisor_model override (see build_supervisor_llm() in supervisor.py and
# --supervisor-models in control_experiment.py) — AUTOML_SUPERVISOR_MODEL
# above remains the default for every other code path.
# Verified live with check_keys.py (minimax-m3.1-flash is a different FAMILY from nemotron). preflight_check.py pings it.
# Model ids on NIM get retired without notice (llama-3.3-70b-instruct now returns HTTP 410): re-run check_keys.py
# before every batch.
AUTOML_SUPERVISOR_MODEL_ALT = os.getenv("AUTOML_SUPERVISOR_MODEL_ALT", "minimaxai/minimax-m3.1-flash")

# ── Report-writing LLM (pipeline_explanation polish pass) ────────────────────
AUTOML_REPORT_MODEL = os.getenv("AUTOML_REPORT_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
AUTOML_REPORT_TEMPERATURE = float(os.getenv("AUTOML_REPORT_TEMPERATURE", "0.3"))
# Hard wall-clock ceiling for the report LLM call, mirroring
# SUPERVISOR_LLM_TIMEOUT_SECONDS in supervisor.py. This call sits AFTER
# training/scoring is done (see generate_pipeline_explanation() in
# model_recommender.py) so it's not on the training-blocking critical path,
# but with no timeout at all it was only ever bounded by the outer process
# kill — far too coarse to give an accurate read on training time.
# AUTOML_REPORT_MODEL defaults to a 550B model (larger/slower than the
# supervisor's models). Default 120s now equals AUTOML_SUPERVISOR_TIMEOUT; raise it if report_llm_error shows timeouts.
AUTOML_REPORT_TIMEOUT = int(os.getenv("AUTOML_REPORT_TIMEOUT", "120"))

# ── Skip the report-writing LLM (opt-in; default OFF so paper runs are unchanged) ──
# When true, generate_pipeline_explanation() returns the deterministic heuristic text (plus the always-on
# correction/diagnostic block) WITHOUT calling AUTOML_REPORT_MODEL. It runs strictly after metrics, ranking and
# recommendations are final, so it cannot change them. Side effect for analysis: report_llm_attempted stays False
# and report_llm_skipped is True, so Section 4c of analyze_control_experiment.py has no report-LLM data for those
# cells - do NOT use this flag for runs whose report-LLM statistics you intend to report. Good for dev/dry runs.
AUTOML_SKIP_REPORT_LLM = os.getenv("AUTOML_SKIP_REPORT_LLM", "false").strip().lower() in {"1", "true", "yes", "on"}

# ── Legacy HuggingFace supervisor config — unused unless you roll back ───────
HF_TOKEN = os.getenv("HF_TOKEN")
HUGGINGFACEHUB_API_TOKEN = HF_TOKEN
AUTOML_SUPERVISOR_TASK = os.getenv("AUTOML_SUPERVISOR_TASK", "text-generation")

# ── Training-plan LLM ─────────────────────────────────────────────────────────
# Was Groq/Llama: switched to NVIDIA NIM because Groq's free-tier 100k-
# tokens/day cap was routinely already exhausted before a control-experiment
# batch even started, making every training_llm_error in that batch the same
# RateLimitError rather than a real per-call failure. See build_training_llm()
# in supervisor.py. GROQ_API_KEY is kept only for the legacy
# build_training_llm_groq() rollback path.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# NOTE: "meta/llama-3.1-70b-instruct" has been retired from NVIDIA's NIM
# catalog (it now 404s on https://integrate.api.nvidia.com/v1/chat/completions
# — this was silently killing every training-plan LLM call in decision_mode
# "llm", see training_llm_error in past control-experiment CSVs). NVIDIA's
# current 70B-class Llama chat model id is "meta/llama-3.3-70b-instruct".
AUTOML_TRAINING_MODEL = os.getenv("AUTOML_TRAINING_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
AUTOML_TRAINING_TEMPERATURE = float(os.getenv("AUTOML_TRAINING_TEMPERATURE", "0.1"))
# 30s was far too short for a 120B reasoning model: every training-plan call hit APITimeoutError -> deterministic fallback.
AUTOML_TRAINING_TIMEOUT = int(os.getenv("AUTOML_TRAINING_TIMEOUT", "90"))

# ── CPU cap for local/laptop runs ─────────────────────────────────────────
# Single source of truth for how many threads any one piece of parallel work
# (BLAS ops, a tree ensemble's own internal parallelism, a tuning search's
# outer parallelism) is allowed to grab. Two layers of "-1 = use every core"
# stacked on top of each other (e.g. HalvingRandomSearchCV(n_jobs=-1) fitting
# RandomForestRegressor(n_jobs=-1) candidates) multiply, not add — that
# nesting, not any single slow model, is what was turning ~seconds-scale
# fits into 180s+ timeouts on a CPU-constrained machine. Override via
# AUTOML_CPU_CAP if you're running on a beefier machine and want more
# parallelism; defaults to a conservative min(4, however many cores exist).
TRAINING_CPU_CAP = int(os.getenv("AUTOML_CPU_CAP", str(min(4, os.cpu_count() or 1))))

# ── Split TRAINING_CPU_CAP across the two parallelism layers ────────────────
# There are two layers that can each grab cores: the outer tuning search
# (HalvingRandomSearchCV parallelizing across CV folds/candidates, see
# fit_n_jobs in workflow.py) and each individual model's own inner
# parallelism (RandomForest's n_jobs, XGBoost/LightGBM/CatBoost's own thread
# pools). Giving the full cap to the outer layer while pinning every model's
# inner n_jobs at exactly 1 doesn't just leave the inner layer's potential
# speedup on the table — it measurably slowed fits down (fit times went UP,
# not down, after that change), so the fix is to split the budget between
# both layers instead of handing it all to one.
#
# math.isqrt gives a roughly-balanced split so the product of the two layers
# stays close to TRAINING_CPU_CAP rather than multiplying past it (e.g. cap
# 4 -> outer=2, inner=2; cap 8 -> outer=4, inner=2). Both floor at 1.
#
# AUTOML_INNER_PARALLELISM selects how the cap is divided:
#   "strict" (default) - every model's own thread pool (RandomForest n_jobs, XGBoost, LightGBM, CatBoost
#                        thread_count) is pinned to 1 and ALL parallelism comes from the outer CV/search
#                        layer, which runs in joblib's "threading" backend. Several native OpenMP/TBB pools
#                        running concurrently inside those worker threads thrash caches and are the suspected
#                        cause of the intermittent Windows access violations (exit code 3221225477), so only
#                        one layer is allowed to fan out. Total threads still equal TRAINING_CPU_CAP.
#   "split"            - the earlier sqrt split (cap 4 -> outer 2 x inner 2). It was measured to be somewhat
#                        faster on a clean run, but it is the configuration that nests native thread pools.
_INNER_MODE = os.getenv("AUTOML_INNER_PARALLELISM", "strict").strip().lower()
if _INNER_MODE == "split":
    TRAINING_INNER_MODEL_N_JOBS = max(1, math.isqrt(TRAINING_CPU_CAP))
else:
    TRAINING_INNER_MODEL_N_JOBS = 1
TRAINING_OUTER_SEARCH_N_JOBS = max(1, TRAINING_CPU_CAP // TRAINING_INNER_MODEL_N_JOBS)

RANDOM_STATE = int(os.getenv("AUTOML_RANDOM_STATE", "42"))
TEST_SIZE = float(os.getenv("AUTOML_TEST_SIZE", "0.2"))
MAX_SAMPLE_ROWS = int(os.getenv("AUTOML_MAX_SAMPLE_ROWS", "8"))
MAX_PROFILE_UNIQUES = int(os.getenv("AUTOML_MAX_PROFILE_UNIQUES", "15"))
MAX_TEXT_FEATURES_PER_COLUMN = int(os.getenv("AUTOML_MAX_TEXT_FEATURES_PER_COLUMN", "200"))
MAX_PIPELINE_COMPONENTS = int(os.getenv("AUTOML_MAX_PIPELINE_COMPONENTS", "50"))
DEFAULT_CLUSTER_CANDIDATES = [2, 3, 4, 5]
ALLOWED_FILE_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json", ".parquet"}

SUPPORTED_TASKS = [
    "binary_classification",
    "multiclass_classification",
    "multilabel_classification",
    "regression",
    "multioutput_regression",
    "clustering",
    "anomaly_detection",
    "time_series_forecasting",
    "recommendation",
    "dimensionality_reduction",
    "association_analysis",
]

PRIMARY_METRIC_BY_TASK = {
    "binary_classification": "f1",
    "multiclass_classification": "f1_macro",
    "multilabel_classification": "f1_micro",
    "regression": "rmse",
    "multioutput_regression": "rmse",
    "clustering": "silhouette_score",
    "anomaly_detection": "f1",
    "time_series_forecasting": "rmse",
    "recommendation": "score",
    "dimensionality_reduction": "explained_variance",
    "association_analysis": "lift",
}

METRIC_OPTIMIZATION = {
    "accuracy": "max",
    "precision": "max",
    "recall": "max",
    "f1": "max",
    "f1_macro": "max",
    "f1_micro": "max",
    "roc_auc": "max",
    "mae": "min",
    "mse": "min",
    "rmse": "min",
    "r2": "max",
    "silhouette_score": "max",
    "mape": "min",
    "explained_variance": "max",
    "lift": "max",
    "score": "max",
}

TARGET_NAME_HINTS = [
    "target",
    "label",
    "class",
    "y",
    "output",
    "outcome",
    "response",
    "churn",
    "price",
    "sale_price",
    "sales",
]

TEXT_NAME_HINTS = ["text", "description", "review", "comment", "message", "title", "content"]
DATE_NAME_HINTS = ["date", "time", "timestamp", "datetime", "created", "updated"]

def find_name_hint_column(columns):
    """Return the column that looks like a target by NAME, or None.

    Pass 1: exact (case-insensitive) match against TARGET_NAME_HINTS, in hint
    priority order. Pass 2: token match, so "House_Price", "SalePrice" and
    "customer-churn" resolve via the hints "price"/"churn". Before this, only
    pass 1 existed, so House_Price fell through to the label-likeness guess and
    picked Num_Bedrooms. Hints shorter than 3 chars ("y") are exact-match only.
    """
    cols = [str(c) for c in columns]
    lower_map = {c.lower(): c for c in cols}
    for hint in TARGET_NAME_HINTS:
        if hint in lower_map:
            return lower_map[hint]

    def _tokens(name):
        spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
        return {t for t in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if t}

    tokens = {c: _tokens(c) for c in cols}
    # "class"/"output" are common feature-name words (Class_Size, Output_Power),
    # so they are only tried after every stronger token hint has failed.
    weak = {"class", "output"}
    ordered = [h for h in TARGET_NAME_HINTS if h not in weak] + [h for h in TARGET_NAME_HINTS if h in weak]
    for hint in ordered:
        if len(hint) < 3:
            continue
        hint_tokens = set(hint.split("_"))
        for c in cols:
            if hint_tokens <= tokens[c]:
                return c
    return None


def str_path(path_obj: Path | str) -> str:
    return str(path_obj)
