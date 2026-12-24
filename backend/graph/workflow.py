from __future__ import annotations

import csv
import json
import math
import os
import re
import threading
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.exceptions import NotFittedError
from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    f_classif,
    f_regression,
)
from sklearn.impute import KNNImputer, MissingIndicator, SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.experimental import enable_halving_search_cv  # noqa: F401 — required before importing HalvingRandomSearchCV
from sklearn.model_selection import (
    train_test_split,
    KFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
    check_cv,
    HalvingRandomSearchCV,
    GroupShuffleSplit,
    ParameterSampler,
)
try:
    from sklearn.model_selection import StratifiedGroupKFold
    _HAS_STRATIFIED_GROUP_KFOLD = True
except ImportError:  # scikit-learn < 1.0
    _HAS_STRATIFIED_GROUP_KFOLD = False
from scipy.stats import loguniform, randint, t as _student_t, uniform
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    Normalizer,
    PolynomialFeatures,
)
from sklearn.svm import OneClassSVM, SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils import resample

from langgraph.graph import END, StateGraph

from config import (
    ARTIFACTS_DIR,
    DATE_NAME_HINTS,
    DEFAULT_CLUSTER_CANDIDATES,
    MAX_PIPELINE_COMPONENTS,
    MAX_PROFILE_UNIQUES,
    MAX_TEXT_FEATURES_PER_COLUMN,
    METRIC_OPTIMIZATION,
    PRIMARY_METRIC_BY_TASK,
    RANDOM_STATE,
    SUPPORTED_TASKS,
    TARGET_NAME_HINTS,
    find_name_hint_column,
    TEST_SIZE,
    TEXT_NAME_HINTS,
    TRAINING_CPU_CAP,
    TRAINING_INNER_MODEL_N_JOBS,
    TRAINING_OUTER_SEARCH_N_JOBS,
)
from graph.state import AutoMLState
from graph.supervisor import run_supervisor_decision


try:
    from xgboost import XGBClassifier as _RawXGBClassifier, XGBRegressor
except Exception:  # pragma: no cover
    _RawXGBClassifier = None
    XGBRegressor = None

# --- add near the top of workflow.py, after imports ---
_INGEST_PROFILE_CACHE: Dict[Tuple[str, float, int], Dict[str, Any]] = {}


def _ingest_cache_key(input_path: str) -> Tuple[str, float, int]:
    st = os.stat(input_path)
    return (input_path, st.st_mtime, st.st_size)


if _RawXGBClassifier is not None:
    class LabelEncodingXGBClassifier(_RawXGBClassifier):
        """XGBClassifier subclass that label-encodes y to contiguous 0..n-1
        integers before fitting and decodes predictions back to the
        original labels.

        prepare_supervised_target() keeps classification targets as their
        original string labels (e.g. '2'/'4', 'M'/'B') for every model in
        this zoo — most sklearn classifiers handle arbitrary class labels
        fine. XGBoost's sklearn API is the exception: it validates that
        binary/multiclass labels are already exactly [0, 1, ..., n_classes-1]
        and raises "Invalid classes inferred from unique values of `y`.
        Expected: [0 1], got [...]" otherwise (it no longer auto-encodes —
        that was the deprecated/removed use_label_encoder path). This
        subclass does that encoding internally so callers can keep treating
        xgboost like every other candidate estimator, with no special-casing
        needed at the training/metrics layer.

        Must stay a plain module-level class (not defined inside a
        function) so it — and any Pipeline/RandomizedSearchCV wrapping it —
        can be pickled by joblib's multiprocessing backend during
        hyperparameter tuning.
        """

        def __init__(self, balance_classes: bool = False, **kwargs):
            # balance_classes: XGBoost has no class_weight parameter, so the
            # "class_weight_balanced" imbalance decision is implemented here as
            # sklearn-style "balanced" per-row sample weights computed inside
            # fit(). Being a constructor param, it survives clone()/set_params()
            # and therefore applies in tuning, CV and the final fit alike.
            self.balance_classes = balance_classes
            super().__init__(**kwargs)

        def fit(self, X, y, **kwargs):
            # Clear any encoder left over from a PRIOR fit() call on this
            # same instance (e.g. RandomizedSearchCV's refit step, or a
            # later full-data retrain reusing best_estimator_). If we don't,
            # the classes_ property below would keep returning the old
            # fit's decoded labels while super().fit() runs below, tripping
            # the same "already fitted with different classes" mismatch
            # this method exists to avoid.
            if hasattr(self, "_target_label_encoder"):
                del self._target_label_encoder

            label_encoder = LabelEncoder()
            y_encoded = label_encoder.fit_transform(y)
            if getattr(self, "balance_classes", False) and kwargs.get("sample_weight") is None:
                kwargs["sample_weight"] = compute_sample_weight("balanced", y_encoded)
            # IMPORTANT: _target_label_encoder is assigned only AFTER
            # super().fit() returns, not before. XGBoost's own fit() reads
            # self.classes_ internally to decide whether this is a fresh
            # fit or a repeat one, and to validate the y it's given against
            # whatever self.classes_ already reports. If we set the encoder
            # first, our classes_ override becomes "active" (returning the
            # decoded ['2','4']-style labels) WHILE super().fit() is still
            # running on the encoded [0,1] y — which xgboost reads as a
            # conflicting repeat-fit and rejects with "Invalid classes
            # inferred... Expected: ['2' '4'], got [0 1]". Keeping our
            # override invisible until after super().fit() finishes lets
            # xgboost's internal bookkeeping run against the encoded labels
            # exactly as it would for a plain XGBClassifier.
            super().fit(X, y_encoded, **kwargs)
            self._target_label_encoder = label_encoder
            return self

        @property
        def classes_(self):
            # Overridden (not assigned in fit()) because current xgboost's
            # sklearn API exposes classes_ as a read-only property on the
            # parent — `self.classes_ = ...` raises "property 'classes_' has
            # no setter". Defining it here as a property on this subclass
            # shadows the parent's descriptor instead of writing through it.
            # Falls back to the parent's own classes_ if fit() hasn't run
            # yet (e.g. class introspection before training).
            le = getattr(self, "_target_label_encoder", None)
            if le is not None:
                # Restore the original label space (e.g. '2'/'4', 'M'/'B')
                # so anything downstream that inspects classes_ — matching
                # predict_proba columns to human-readable class names —
                # sees the real labels, not the encoded [0, 1, ...].
                # LabelEncoder.classes_ is sorted the same way sklearn
                # sorts classes_ internally, so column order in
                # predict_proba is unaffected.
                return le.classes_
            return super().classes_

        def predict(self, X, **kwargs):
            y_encoded_pred = super().predict(X, **kwargs)
            return self._target_label_encoder.inverse_transform(
                np.asarray(y_encoded_pred).astype(int)
            )
else:
    LabelEncodingXGBClassifier = None

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
except Exception:  # pragma: no cover
    LGBMClassifier = None
    LGBMRegressor = None

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
except Exception:  # pragma: no cover
    CatBoostClassifier = None
    CatBoostRegressor = None


UNSUPPORTED_ADVANCED_TASKS = {"time_series_forecasting", "recommendation", "association_analysis"}


class SingleTextColumnExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            series = X.iloc[:, 0]
        elif isinstance(X, pd.Series):
            series = X
        else:
            arr = np.asarray(X)
            if arr.ndim == 2:
                arr = arr[:, 0]
            series = pd.Series(arr)
        return series.fillna("").astype(str).values

    def get_feature_names_out(self, input_features=None):
        # 1-in-1-out (extracts a single text column unchanged) — pass the
        # real column name through so downstream steps (and ultimately
        # _extract_feature_importance) see it instead of a generic label.
        if input_features is not None and len(input_features):
            return np.asarray([str(input_features[0])], dtype=object)
        return np.asarray(["text"], dtype=object)


class DateFeatureExtractor(BaseEstimator, TransformerMixin):
    """Note: fit()/transform() get called once per CV fold x candidate x
    successive-halving round during hyperparameter tuning — potentially
    hundreds of times in a single run. Detecting the datetime format is
    done ONCE per column here (in fit(), on a small sample) and cached in
    self.formats_, so transform() can use pandas' fast vectorized parser
    (format=<cached>) instead of re-triggering pandas' per-row dateutil
    fallback on every single call. Without this, an ambiguous format
    (e.g. "%d-%m-%Y %H:%M", which pandas can't auto-infer) makes every
    fold parse the whole column row-by-row via dateutil — 10-100x slower
    than format-based parsing — and that cost compounds across every
    fold/candidate/round, which is what actually blew up run time here,
    not a deadlock.
    """

    def fit(self, X, y=None):
        if isinstance(X, pd.Series):
            X = X.to_frame()
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        self.formats_ = {}
        for col in X.columns:
            # Sample up to 200 non-null values to infer a single consistent
            # format string. If the column doesn't have one consistent
            # format (mixed formats, or truly ambiguous), fall back to None
            # so transform() uses the original (slower but tolerant)
            # unformatted parse for that column only.
            sample = X[col].dropna().astype(str).head(200)
            fmt = None
            if len(sample):
                try:
                    # infer_datetime_format-style detection: try each of a
                    # handful of common formats against the full sample
                    # before giving up and leaving it to dateutil.
                    for candidate_fmt in (
                        "%d-%m-%Y %H:%M", "%d-%m-%Y", "%Y-%m-%d %H:%M:%S",
                        "%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%m/%d/%Y %H:%M",
                    ):
                        parsed = pd.to_datetime(sample, format=candidate_fmt, errors="coerce")
                        if parsed.notna().mean() >= 0.95:
                            fmt = candidate_fmt
                            break
                except Exception:
                    fmt = None
            self.formats_[col] = fmt
        return self

    def transform(self, X):
        if isinstance(X, pd.Series):
            X = X.to_frame()
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        formats = getattr(self, "formats_", {})
        features = []
        for col in X.columns:
            fmt = formats.get(col)
            if fmt is not None:
                dt = pd.to_datetime(X[col], format=fmt, errors="coerce")
            else:
                dt = pd.to_datetime(X[col], errors="coerce")
            frame = pd.DataFrame(
                {
                    f"{col}_year": dt.dt.year,
                    f"{col}_month": dt.dt.month,
                    f"{col}_day": dt.dt.day,
                    f"{col}_dayofweek": dt.dt.dayofweek,
                    f"{col}_quarter": dt.dt.quarter,
                    f"{col}_is_month_end": dt.dt.is_month_end.astype(float),
                }
            )
            features.append(frame)
        if not features:
            return np.empty((len(X), 0))
        return pd.concat(features, axis=1).astype(float).to_numpy()

    def get_feature_names_out(self, input_features=None):
        # Mirrors the {col}_year/{col}_month/... naming transform() already
        # builds, per input column, in the same order — so ColumnTransformer
        # can trace importances back to the real date column instead of
        # falling back to generic feature_N labels.
        cols = list(input_features) if input_features is not None else list(getattr(self, "formats_", {}).keys())
        suffixes = ["year", "month", "day", "dayofweek", "quarter", "is_month_end"]
        return np.asarray([f"{c}_{s}" for c in cols for s in suffixes], dtype=object)


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Clips numeric columns to a bound learned on the training fold only,
    so no test-set information leaks into the clipping bounds."""

    # Columns with this many distinct values or fewer (binary flags, small
    # ordinal codes) are never clipped: a z-score bound on a rare 0/1 flag
    # sits near its mean and would squash the minority class toward it.
    LOW_CARDINALITY_MAX = 10

    def __init__(self, method: str = "clip_iqr"):
        self.method = method

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.lower_ = {}
        self.upper_ = {}
        self.skipped_low_cardinality_ = []
        if self.method == "none":
            return self
        for col in X.columns:
            series = pd.to_numeric(X[col], errors="coerce")
            if series.nunique(dropna=True) <= self.LOW_CARDINALITY_MAX:
                self.skipped_low_cardinality_.append(col)
                continue
            if self.method == "clip_zscore":
                mean, std = series.mean(), series.std()
                std = std if std and std > 0 else 1.0
                self.lower_[col] = mean - 3 * std
                self.upper_[col] = mean + 3 * std
            else:  # clip_iqr / remove_iqr both use IQR bounds for clipping at transform time
                q1, q3 = series.quantile(0.25), series.quantile(0.75)
                iqr = q3 - q1
                if pd.notna(iqr) and iqr > 0:
                    self.lower_[col] = q1 - 1.5 * iqr
                    self.upper_[col] = q3 + 1.5 * iqr
                else:
                    self.lower_[col] = series.min()
                    self.upper_[col] = series.max()
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        if self.method == "none":
            return X.to_numpy(dtype=float)
        for col in X.columns:
            series = pd.to_numeric(X[col], errors="coerce")
            lo = self.lower_.get(col)
            hi = self.upper_.get(col)
            if lo is not None and hi is not None:
                series = series.clip(lower=lo, upper=hi)
            X[col] = series
        return X.to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        # 1:1 passthrough — clipping changes values, not column identity.
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray(list(self.lower_.keys()), dtype=object)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Encodes each categorical column as its relative frequency in the
    training fold — a lightweight, leak-safe alternative to one-hot for
    high-cardinality columns."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.freq_maps_ = {}
        for col in X.columns:
            counts = X[col].astype(str).value_counts(normalize=True)
            self.freq_maps_[col] = counts.to_dict()
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for col in X.columns:
            freq_map = self.freq_maps_.get(col, {})
            X[col] = X[col].astype(str).map(freq_map).fillna(0.0)
        return X.to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        # 1:1 passthrough — same column count in and out, just re-valued.
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray(list(self.freq_maps_.keys()), dtype=object)


def _append_workflow(state: AutoMLState, node_name: str) -> None:
    state.setdefault("workflow_path", []).append(node_name)


def _warn(state: AutoMLState, message: str) -> None:
    state.setdefault("warnings", []).append(message)

def _trace(state: AutoMLState, title: str, detail: str, rule: Optional[str] = None) -> None:
    """
    Appends one entry to the deterministic decision log. Every call site
    reads values already computed by real preprocessing/training code —
    nothing here is LLM-written, so the trace can never claim something
    that didn't actually happen.
    """
    trace = state.setdefault("decision_trace", [])
    trace.append({"step": len(trace) + 1, "title": title, "detail": detail, "rule": rule})


def _error(state: AutoMLState, message: str) -> None:
    state.setdefault("errors", []).append(message)


# ── Live training progress ───────────────────────────────────────────────
# app.py registers a callback per run_id before invoking the graph, so that
# real per-model events (not scripted/fake timing) can stream out over SSE.
# Kept decoupled from AutoMLState's TypedDict schema on purpose — LangGraph
# only merges declared state keys between nodes, so a callable stashed in
# state could silently get dropped. A plain module-level registry keyed by
# run_id sidesteps that entirely.
_PROGRESS_CALLBACKS: Dict[str, Any] = {}


def register_progress_callback(run_id: str, callback) -> None:
    """Register a `callback(pct: float, msg: str, log_type: str) -> None` for run_id."""
    _PROGRESS_CALLBACKS[run_id] = callback


def unregister_progress_callback(run_id: str) -> None:
    _PROGRESS_CALLBACKS.pop(run_id, None)


def _emit_progress(state: AutoMLState, pct: float, msg: str, log_type: str = "") -> None:
    callback = _PROGRESS_CALLBACKS.get(state.get("run_id"))
    if not callback:
        return
    try:
        callback(pct, msg, log_type)
    except Exception:
        pass


def read_csv_smart(source: Any, nrows: Optional[int] = None) -> Tuple[pd.DataFrame, Optional[str]]:
    """Delimiter-robust drop-in replacement for `pd.read_csv(source, nrows=...)`.

    `source` can be anything pandas already accepts for read_csv — a path
    (str/Path) or a file-like/bytes buffer (e.g. io.BytesIO from an
    in-memory upload). Returns (dataframe, delimiter_warning);
    delimiter_warning is None unless a re-sniff actually happened.

    This is the single source of truth for CSV parsing everywhere in the
    app — factored out of read_tabular_file() below so every OTHER call
    site that parses an uploaded/on-disk CSV (dataset preview/detect_problem,
    model-recommendation preview, correlation plots, column-distribution
    plots, Dataset Studio edits, batch prediction) gets the same delimiter
    robustness as the main training ingest path, instead of each one
    silently producing a single mega-column on files like UCI's
    bank-full.csv (semicolon-delimited). A real tabular CSV almost never
    has exactly 1 column — that shape means the delimiter guess (pandas
    defaults to ",") was wrong, and every field on every row got crammed
    into one string instead of being split into columns. Left uncaught,
    this is silently catastrophic downstream: looks_like_multilabel() sees
    a column packed with "," / ";" / "|" and flags it as a multilabel
    target, infer_task_type_node then selects multilabel_classification,
    and once that one mega-column becomes target_column, feature_df ends up
    with ZERO columns — which crashes group_aware_train_test_split() at
    hash_pandas_object() deep into training instead of failing fast and
    clearly at ingest time. Outside the main training path, the same
    single-column shape just as silently breaks dataset previews,
    correlation/distribution plots, and Dataset Studio edits — no crash,
    just a UI that quietly shows one garbled column instead of the real
    schema, which is just as confusing to hand to someone evaluating a demo.
    """
    is_buffer = hasattr(source, "read")
    raw_bytes: Optional[bytes] = None
    buf_start = 0
    if is_buffer:
        # A seekable buffer is re-read in place via seek(): the old code did source.read() into a full bytes copy,
        # which doubled peak memory for a big upload. Only non-seekable streams still get buffered.
        try:
            buf_start = source.tell()
            source.seek(buf_start)
        except Exception:  # noqa: BLE001 — not seekable
            raw_bytes = source.read()

    def _open():
        if is_buffer:
            if raw_bytes is not None:
                import io
                return io.BytesIO(raw_bytes)
            source.seek(buf_start)
            return source
        return source  # a path — pandas can reopen it as many times as needed

    def _read(sep: Optional[str] = None) -> pd.DataFrame:
        kwargs: Dict[str, Any] = {}
        if nrows is not None:
            kwargs["nrows"] = nrows
        if sep is not None:
            kwargs["sep"] = sep
        return pd.read_csv(_open(), **kwargs)

    df = _read()
    delimiter_warning = None
    if df.shape[1] == 1:
        try:
            if is_buffer:
                if raw_bytes is not None:
                    sample = raw_bytes[:65536].decode("utf-8", errors="ignore")
                else:
                    source.seek(buf_start)
                    head = source.read(65536)
                    sample = head.decode("utf-8", errors="ignore") if isinstance(head, (bytes, bytearray)) else str(head)
            else:
                with open(source, "r", encoding="utf-8", errors="ignore") as f:
                    sample = f.read(65536)
            sniffed = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            if sniffed.delimiter != ",":
                resniffed = _read(sep=sniffed.delimiter)
                if resniffed.shape[1] > 1:
                    df = resniffed
                    delim_label = {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}.get(
                        sniffed.delimiter, repr(sniffed.delimiter)
                    )
                    delimiter_warning = (
                        f"This CSV parsed as a single column with the default comma "
                        f"delimiter — re-read using a detected {delim_label} delimiter "
                        f"instead, producing {df.shape[1]} columns."
                    )
        except Exception:
            # Sniffing is a best-effort improvement over the comma default —
            # if it fails for any reason, fall through to the plain
            # comma-parsed single-column df rather than raising here;
            # downstream validation still catches genuinely broken files,
            # just without this specific diagnosis.
            pass
    return df, delimiter_warning


def read_tabular_file(path: str) -> Tuple[pd.DataFrame, Optional[str]]:
    """Returns (dataframe, delimiter_warning). delimiter_warning is None
    unless a CSV's default comma-parse produced a single suspicious column
    and had to be re-read with a sniffed delimiter — see read_csv_smart()."""
    ext = Path(path).suffix.lower()
    if ext == ".csv":
        return read_csv_smart(path)
    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(path), None
    if ext == ".json":
        return pd.read_json(path), None
    if ext == ".parquet":
        return pd.read_parquet(path), None
    raise ValueError(f"Unsupported file type: {ext}")


def make_unique_columns(columns: Iterable[Any]) -> List[str]:
    seen: Dict[str, int] = {}
    unique = []
    for raw in columns:
        base = str(raw).strip() or "column"
        if base not in seen:
            seen[base] = 0
            unique.append(base)
        else:
            seen[base] += 1
            unique.append(f"{base}_{seen[base]}")
    return unique


def safe_jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, (pd.Series,)):
        return value.to_dict()
    if pd.isna(value):
        return None
    return value


def parseable_datetime_ratio(series: pd.Series) -> float:
    if series.dropna().empty:
        return 0.0
    sample = series.dropna().astype(str).head(100)

    parsed = pd.to_datetime(
        sample,
        errors="coerce",
        format="mixed"
            )
    return float(parsed.notna().mean())


# Integer columns whose NAME says they are nominal codes (a course id, an
# occupation code, a marital-status code...) are categorical even though pandas
# stores them as ints. Treating them as numbers imposes a fake order/distance
# (course 9254 is not "bigger" than 9070), which hurts linear/kernel models.
# Detection is deliberately conservative: name hint AND integral values AND
# 3..INT_CODE_MAX_UNIQUE distinct values AND no quantity-like token in the name.
# Binary columns stay numeric (one 0/1 column already is its one-hot encoding).
# Set AUTOML_INT_CODE_CATEGORICALS=false to reproduce the old behaviour.
INT_CODE_CATEGORICAL_DETECTION = os.getenv("AUTOML_INT_CODE_CATEGORICALS", "true").lower() == "true"
INT_CODE_MAX_UNIQUE = 60
INT_CODE_NAME_HINTS = (
    "mode", "course", "occupation", "qualification", "marital", "nationality", "nacionality",
    "country", "region", "city", "zip", "postal", "department", "category", "type", "status",
    "code", "gender", "sex", "race", "ethnic", "religion", "school", "major", "branch",
)
INT_CODE_EXCLUDE_TOKENS = (
    "grade", "score", "rate", "amount", "count", "number", "num_", "age", "year", "units",
    "price", "total", "avg", "mean", "sum", "ratio", "pct", "percent", "hours", "days",
    "income", "salary", "balance", "rank", "order", "level", "(approved)", "(enrolled)",
)


def _looks_like_integer_code(series: pd.Series, lower_name: str) -> bool:
    if not INT_CODE_CATEGORICAL_DETECTION:
        return False
    if not any(h in lower_name for h in INT_CODE_NAME_HINTS):
        return False
    if any(t in lower_name for t in INT_CODE_EXCLUDE_TOKENS):
        return False
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.empty:
        return False
    if not bool(np.all(np.isclose(vals.to_numpy(dtype=float) % 1, 0))):
        return False
    n_unique = int(vals.nunique())
    return 3 <= n_unique <= INT_CODE_MAX_UNIQUE and n_unique <= max(3, 0.2 * len(vals))


def infer_semantic_type(series: pd.Series, column_name: str) -> str:
    lower_name = str(column_name).lower()

    if pd.api.types.is_bool_dtype(series):
        return "bool"
    if pd.api.types.is_numeric_dtype(series):
        if _looks_like_integer_code(series, lower_name):
            return "categorical"
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    ratio = parseable_datetime_ratio(series)
    if ratio >= 0.8 and any(hint in lower_name for hint in DATE_NAME_HINTS):
        return "datetime"

    series_non_null = series.dropna().astype(str)
    if series_non_null.empty:
        return "categorical"

    avg_length = float(series_non_null.str.len().mean())
    whitespace_ratio = float(series_non_null.str.contains(r"\s").mean())
    unique_ratio = float(series_non_null.nunique() / max(len(series_non_null), 1))

    if any(hint in lower_name for hint in TEXT_NAME_HINTS):
        return "text"
    if avg_length > 20 or whitespace_ratio > 0.35 or unique_ratio > 0.5:
        return "text"
    return "categorical"


def looks_like_multilabel(series: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    sample = series.dropna().astype(str).head(50)
    if sample.empty:
        return False
    return float(sample.str.contains(r"[,;|]").mean()) >= 0.5


def build_schema(df: pd.DataFrame) -> Dict[str, Any]:
    schema: Dict[str, Any] = {}
    for col in df.columns:
        series = df[col]
        semantic = infer_semantic_type(series, col)
        non_null = series.dropna()
        samples = [safe_jsonable(v) for v in non_null.head(MAX_PROFILE_UNIQUES).tolist()]
        schema[col] = {
            "dtype": str(series.dtype),
            "semantic_type": semantic,
            "missing_count": int(series.isna().sum()),
            "missing_pct": round(float(series.isna().mean()), 4),
            "unique_count": int(series.nunique(dropna=True)),
            "sample_values": samples,
            "looks_multilabel": bool(looks_like_multilabel(series)),
            "parseable_datetime_ratio": round(parseable_datetime_ratio(series), 4),
        }
    return schema


def profile_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    schema = build_schema(df)
    numeric_cols = [c for c in df.columns if schema[c]["semantic_type"] == "numeric"]
    estimated_high_dimensional_features = 0
    for col, summary in schema.items():
        if summary["semantic_type"] in {"categorical", "bool"}:
            estimated_high_dimensional_features += min(summary["unique_count"], 50)
        elif summary["semantic_type"] == "text":
            estimated_high_dimensional_features += MAX_TEXT_FEATURES_PER_COLUMN
        elif summary["semantic_type"] == "datetime":
            estimated_high_dimensional_features += 6
        else:
            estimated_high_dimensional_features += 1

    outliers = {}
    skewness = {}
    for col in numeric_cols:
        s = pd.to_numeric(df[col], errors="coerce")
        if s.dropna().empty:
            continue
        # Binary flags / small ordinal codes: skew and IQR "outliers" are
        # artifacts of class balance, not data problems. Report neutral values
        # so the skew advisory and the outlier clipper never target them.
        if s.nunique(dropna=True) <= OutlierClipper.LOW_CARDINALITY_MAX:
            outliers[col] = 0
            skewness[col] = 0.0
            continue
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        if pd.notna(iqr) and iqr > 0:
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outliers[col] = int(((s < lower) | (s > upper)).sum())
        else:
            outliers[col] = 0
        skewness[col] = round(float(s.skew()), 4) if s.dropna().shape[0] > 2 else 0.0

    correlations = {}
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr(numeric_only=True).round(3)
        correlations = corr.fillna(0).to_dict()

    missing_cells = int(df.isna().sum().sum())
    # class_balance: smallest/largest class-count ratio for every low-cardinality column (any of them could be the
    # target). Lets the deterministic fallback, and the LLM supervisor via the profile in its prompt, set
    # imbalance_handling from the data instead of a blanket default.
    class_balance: Dict[str, float] = {}
    for _col in df.columns:
        try:
            _vc = df[_col].value_counts(dropna=True)
        except Exception:  # unhashable / exotic column
            continue
        if 2 <= len(_vc) <= MAX_TARGET_CLASSES and int(_vc.max()) > 0:
            class_balance[str(_col)] = round(float(_vc.min()) / float(_vc.max()), 4)
    numeric_col_count = len(numeric_cols)
    categorical_col_count = int(sum(
        1 for s in schema.values() if s["semantic_type"] in {"categorical", "bool", "text"}
    ))
    datetime_col_count = int(sum(1 for s in schema.values() if s["semantic_type"] == "datetime"))

    return {
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells": missing_cells,
        "numeric_column_count": numeric_col_count,
        "categorical_column_count": categorical_col_count,
        "datetime_column_count": datetime_col_count,
        "column_summaries": schema,
        "numeric_columns": numeric_cols,
        "outliers": outliers,
        "skewness": skewness,
        "correlations": correlations,
        "estimated_high_dimensional_features": int(estimated_high_dimensional_features),
        "class_balance": class_balance,
    }


def resolve_target_column(
    df: pd.DataFrame,
    selected_task: str,
    target_hint: Optional[str],
    supervisor_target: Optional[str],
    supervisor_target_detection_method: Optional[str] = None,
) -> Tuple[Optional[str], str]:
    """Returns (target_column, resolution_method). resolution_method is one of:
    "none" (unsupervised task, no target needed), "user_hint", "supervisor",
    "supervisor_last_resort_guess" (supervisor_target came from the
    supervisor's own last-resort guess — see target_detection_method in
    supervisor.py's _deterministic_fallback_decision/_detect_target_from_schema
    — rather than a real hint/goal/LLM signal), "name_hint" (matched a
    TARGET_NAME_HINTS token), or "last_column_guess" (no signal at all —
    blindly picked the last column, only reachable when there was no
    supervisor_target at all). Callers should treat both
    "supervisor_last_resort_guess" and "last_column_guess" as worth surfacing
    to the user rather than resolving silently, since on a messy/unlabeled
    dataset either can just as easily land on an ID column or a free-text
    field. supervisor_target_detection_method is what actually distinguishes
    these two now-separate guess paths — without it, a supervisor-side
    last-resort guess used to look identical to a confident "supervisor"
    resolution and never got flagged."""
    if selected_task in {"clustering", "anomaly_detection", "dimensionality_reduction"}:
        return None, "none"
    if target_hint and target_hint in df.columns:
        return target_hint, "user_hint"
    if supervisor_target and supervisor_target in df.columns:
        if supervisor_target_detection_method == "last_resort_guess":
            return supervisor_target, "supervisor_last_resort_guess"
        return supervisor_target, "supervisor"

    hinted = find_name_hint_column(df.columns)
    if hinted:
        return hinted, "name_hint"
    if len(df.columns) > 0:
        return str(df.columns[-1]), "last_column_guess"
    return None, "none"



# ═════════════════════════════════════════════════════════════════════════════
# Target arbitration, leakage guard and adaptive missing-value planning.
#
# WHY: the supervisor LLM twice picked `country` (49 classes, 16 singletons) as
# the label on the earthquake file, and every categorical column was mode-filled
# (continent 74% missing, alert 47%). The LLM still PROPOSES the target; these
# helpers decide whether the proposal is usable and whether the goal text names
# a better column. See _arbitrate_target() and plan_missing_values().
# ═════════════════════════════════════════════════════════════════════════════

MAX_TARGET_CLASSES = 30          # a categorical label with more classes is not a usable label
MISSING_DROP_THRESHOLD = 0.70    # column with >= this share missing is dropped (mostly imputed)
MISSING_FLAG_THRESHOLD = 0.05    # >= this: numeric gets an indicator column, categorical gets "missing"

# Post-event / derived columns that data alone cannot prove are leaky. Domain
# knowledge, keyed by lower-cased target name; edit for your datasets. Applied
# only to columns that actually exist. Every drop is logged in hard_corrections.
TARGET_LEAKAGE_EXCLUDES: Dict[str, List[str]] = {
    "magnitude": ["title", "sig", "mmi", "cdi", "alert", "tsunami"],
    "alert": ["sig", "mmi", "cdi"],
    # UCI bank-marketing (target "y"): `duration` is the length of the call that produced the
    # outcome, unknown before the call; the dataset documentation says to discard it for any
    # realistic predictive model. Applied only when a `duration` column exists; logged as a
    # hard correction in the report.
    "y": ["duration"],
    # Kaggle/UCI bank-marketing variant where the target column is named "deposit".
    "deposit": ["duration"],
}

_GOAL_FEATURE_CLAUSE = re.compile(r"\b(from|using|based on|given|with|by)\b", re.I)


def _stem_token(token: str) -> str:
    token = token.lower()
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 2 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def _column_name_tokens(name: str) -> List[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    return [_stem_token(t) for t in re.split(r"[^A-Za-z0-9]+", spaced) if t]


def goal_named_columns(goal: str, columns: Iterable[str]) -> List[str]:
    """Columns whose every name token appears in the TARGET clause of the goal.

    Only the text before from/using/based on/given/with/by is searched, so in
    "predict magnitude from depth and location" only `magnitude` can match —
    depth/location are features. Multi-token names beat shorter ones
    ("sale_price" over "price"). Plurals/-ing/-ed are stemmed on both sides.
    """
    if not goal:
        return []
    head = _GOAL_FEATURE_CLAUSE.split(str(goal), maxsplit=1)[0]
    stems = {_stem_token(t) for t in re.findall(r"[A-Za-z0-9]+", head.lower())}
    hits = [
        (c, len(_column_name_tokens(c)))
        for c in columns
        if _column_name_tokens(c) and all(t in stems for t in _column_name_tokens(c))
    ]
    if not hits:
        return []
    best = max(n for _, n in hits)
    return [c for c, n in hits if n == best]


def validate_target(df: pd.DataFrame, col: str) -> List[str]:
    """Empty list = usable as a target; otherwise the reasons it is not."""
    s = df[col]
    n_labelled = int(s.notna().sum())
    n_unique = int(s.nunique(dropna=True))
    problems: List[str] = []
    if n_labelled < 30:
        problems.append(f"only {n_labelled} labelled rows")
    if n_unique < 2:
        problems.append("constant column")
    if not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        if n_labelled and n_unique / n_labelled > 0.9:
            problems.append("near-unique (ID-like)")
        if n_unique > MAX_TARGET_CLASSES:
            problems.append(f"high-cardinality categorical ({n_unique} classes)")
        counts = s.value_counts()
        if len(counts) and float((counts == 1).mean()) > 0.2:
            problems.append("many classes appear only once")
        if n_labelled and float(s.dropna().astype(str).str.len().mean()) > 40:
            problems.append("free text")
    return problems


def _task_for_target(df: pd.DataFrame, target: str) -> str:
    s = df[target].dropna()
    numeric = pd.to_numeric(s, errors="coerce")
    if len(s) and float(numeric.notna().mean()) >= 0.95:
        n_unique = int(numeric.nunique())
        integer_like = bool((numeric.dropna() % 1 == 0).all())
        if n_unique <= 10 and integer_like:
            return "binary_classification" if n_unique == 2 else "multiclass_classification"
        return "regression"
    return "binary_classification" if s.nunique() == 2 else "multiclass_classification"


_DEFAULT_METRICS_BY_TASK: Dict[str, List[str]] = {
    "binary_classification": ["f1", "accuracy", "precision", "recall", "roc_auc"],
    "multiclass_classification": ["f1_macro", "accuracy", "precision", "recall"],
    "regression": ["rmse", "mae", "r2"],
}


def _v2_guards_enabled() -> bool:
    """AUTOML_V2_GUARDS=true turns on the v2 behavioural guards (task correction for
    continuous targets, oversampling size caps). Read per call so a run's setting is
    never cached across experiments. The effective value is stored in state["v2_guards"]."""
    return os.environ.get("AUTOML_V2_GUARDS", "false").strip().lower() in {"1", "true", "yes", "on"}


def _target_is_clearly_continuous(df: pd.DataFrame, target: str) -> bool:
    """True only when a classification task on this target is objectively wrong.

    Deliberately stricter than _task_for_target(): an integer-coded target needs MORE than
    20 distinct values (a 12-class integer label is a plausible classifier and is left
    alone), and a non-integer numeric target needs more than 10. Both need >= 95% numeric
    values and at least 20 labelled rows, so small or text targets never trigger it."""
    s = df[target].dropna()
    if len(s) < 20:
        return False
    numeric = pd.to_numeric(s, errors="coerce")
    if float(numeric.notna().mean()) < 0.95:
        return False
    vals = numeric.dropna()
    n_unique = int(vals.nunique())
    integer_like = bool((vals % 1 == 0).all())
    return n_unique > 20 if integer_like else n_unique > 10


# Oversampling caps (only enforced when the v2 guards are on).
OVERSAMPLE_MAX_CLASSES = 50
OVERSAMPLE_MAX_BYTES = 2 * 1024 ** 3


def _oversample_skip_suffix(state: AutoMLState) -> str:
    """Text appended to the report's imbalance field when oversampling was requested but did
    not happen, so the narrative cannot claim an oversample that never ran."""
    if state.get("oversample_applied") is not False:
        return ""
    reason = str(state.get("oversample_skip_reason") or "unknown reason")
    if reason.startswith("classes already balanced"):
        return ""
    return f" [oversampling was requested but NOT applied: {reason}]"


def _arbitrate_target(
    state: AutoMLState, df: pd.DataFrame, task: str, current: Optional[str], method: str
) -> Tuple[Optional[str], str]:
    """The LLM proposes, this decides. Returns (target, resolution_method).

    1. a user hint is never touched (caller skips this function);
    2. exactly one VALID column named in the goal's target clause wins;
    3. otherwise a proposal that validates is kept;
    4. otherwise no guess: returns (None, "needs_user_input") so the run fails
       loudly with the candidate list instead of training on `country`.
    When the target changes the task is re-derived (unless manual mode) and the
    supervisor decision's task/metrics are updated so later nodes stay consistent.
    """
    cols = [c for c in df.columns]
    goal = state.get("user_goal", "") or ""
    named_ok = [c for c in goal_named_columns(goal, cols) if not validate_target(df, c)]
    problems = validate_target(df, current) if current in df.columns else ["not in dataset"]

    new: Optional[str] = None
    why = ""
    if len(named_ok) == 1 and named_ok[0] != current:
        new, why = named_ok[0], f"the goal text names '{named_ok[0]}' as what to predict"
        if not problems:
            why += f"; '{current}' was the {method} pick"
    elif problems:
        if named_ok:
            new, why = named_ok[0], f"'{current}' is not a usable target ({'; '.join(problems)})"
        else:
            candidates = [
                c for c in cols
                if not validate_target(df, c)
                and (pd.api.types.is_bool_dtype(df[c]) or df[c].nunique() <= 10
                     or pd.api.types.is_numeric_dtype(df[c]))
            ][:8]
            _warn(
                state,
                f"Target '{current}' is not usable ({'; '.join(problems)}) and the goal names no "
                f"column. Refusing to guess. Pin the target (target_column_hint / "
                f"--target-column-map). Plausible candidates: {candidates}",
            )
            return None, "needs_user_input"

    if new is None:
        return current, method

    _record_hard_correction(state, field="target_column", was=current, now=new, reason=why)
    state["target_column"] = new
    decision = state.get("supervisor_decision") or {}
    decision["target_column"] = new
    decision["target_detection_method"] = "goal_text"

    if state.get("mode") != "manual":
        new_task = _task_for_target(df, new)
        if new_task != task:
            _record_hard_correction(
                state, field="selected_task", was=task, now=new_task,
                reason=f"target changed to '{new}', which is a {new_task.replace('_', ' ')} column",
            )
            state["selected_task"] = new_task
            decision["final_selected_task"] = new_task
            decision["suggested_task"] = new_task
            decision["metrics"] = list(_DEFAULT_METRICS_BY_TASK.get(new_task, decision.get("metrics", [])))
    return new, "goal_text_arbitrated"


def find_leaky_columns(df: pd.DataFrame, target: str, corr_thresh: float = 0.995,
                       text_hit_thresh: float = 0.5, max_rows: int = 3000) -> Dict[str, str]:
    """Data-driven leakage: near-copies of a numeric target, and text columns
    that embed the target's number or string (title "M 7.0 - ..." for magnitude,
    location "... Chile" for country). Cannot catch partly-derived columns such
    as sig/mmi/cdi — those come from TARGET_LEAKAGE_EXCLUDES."""
    if target not in df.columns:
        return {}
    full_df = df                              # numeric near-copy checks use ALL rows (cheap, vectorised)
    if len(df) > max_rows:                    # the per-row text checks below keep the sample cap (python loops)
        df = df.sample(max_rows, random_state=RANDOM_STATE)
    y = df[target]
    y_num = pd.to_numeric(y, errors="coerce")
    y_continuous = y_num.notna().mean() > 0.9 and y_num.nunique() > 10
    out: Dict[str, str] = {}
    for c in df.columns:
        if c == target:
            continue
        s = df[c]
        m = y.notna() & s.notna()
        if int(m.sum()) < 20:
            continue
        try:
            if pd.api.types.is_numeric_dtype(s) and y_continuous:
                # Full-data Pearson AND Spearman: Pearson catches linear copies; Spearman also catches monotone
                # transforms of the target (log/sqrt/rank of price), whose Pearson r can sit well below the threshold.
                fs, fy = full_df[c], pd.to_numeric(full_df[target], errors="coerce")
                fm = fs.notna() & fy.notna()
                if int(fm.sum()) >= 20:
                    sv, yv = fs[fm].astype(float), fy[fm]
                    rp, rs = sv.corr(yv), sv.corr(yv, method="spearman")
                    best = max(abs(rp) if pd.notna(rp) else 0.0, abs(rs) if pd.notna(rs) else 0.0)
                    if best >= corr_thresh:
                        kind = "pearson" if (pd.notna(rp) and abs(rp) >= corr_thresh) else "spearman/monotone"
                        out[c] = f"near-copy of target (|corr|={best:.3f}, {kind})"
            elif not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                txt = s[m].astype(str)
                if y_continuous:
                    nums = txt.str.findall(r"\d+\.?\d*")
                    hit = float(np.mean([
                        any(abs(float(x) - t) < 0.05 for x in ns) for ns, t in zip(nums, y_num[m].values)
                    ]))
                else:
                    yv = y[m].astype(str)
                    long_enough = yv.str.len() >= 4        # "1"/"no" are substrings of everything
                    if int(long_enough.sum()) < 20:
                        continue
                    hit = float(np.mean([
                        t.lower() in v.lower() for t, v in zip(yv[long_enough], txt[long_enough])
                    ]))
                if hit >= text_hit_thresh:
                    out[c] = f"text embeds the target value in {hit:.0%} of rows"
        except Exception:
            continue
    return out


def leakage_columns_to_drop(df: pd.DataFrame, target: Optional[str]) -> Dict[str, str]:
    if not target or target not in df.columns:
        return {}
    # Tier 1 - data-driven (near-copies of a numeric target; text that embeds the target value).
    found = {c: f"data-driven: {r}" for c, r in find_leaky_columns(df, target).items()}
    # Tier 2 - EXPERT ANNOTATIONS: partly-derived / post-event columns (earthquake sig/mmi/cdi, bank `duration`)
    # that no correlation or text heuristic can prove. Switch off with AUTOML_EXPERT_LEAK_EXCLUDES=0 to run the
    # data-driven-only ablation and report the difference.
    if os.environ.get("AUTOML_EXPERT_LEAK_EXCLUDES", "1") != "0":
        for col in TARGET_LEAKAGE_EXCLUDES.get(str(target).lower(), []):
            if col in df.columns and col != target:
                found.setdefault(col, f"expert annotation: known post-event/derived column for target '{target}'")
    return found


def plan_missing_values(
    feature_df: pd.DataFrame,
    drop_above: float = MISSING_DROP_THRESHOLD,
    flag_above: float = MISSING_FLAG_THRESHOLD,
) -> Dict[str, Dict[str, Any]]:
    """Per-column missing-value plan from missing rate + dtype.

      >= drop_above          -> drop (mostly imputed, adds noise)
      numeric  >= flag_above -> supervisor's strategy + a missing-indicator column
      categorical >= flag    -> constant "missing" category (a blank `alert`
                                means "no alert issued", not "green")
      below flag_above       -> the supervisor's strategy, unchanged
    """
    plan: Dict[str, Dict[str, Any]] = {}
    for c in feature_df.columns:
        p = float(feature_df[c].isna().mean())
        if p == 0:
            continue
        if p >= drop_above:
            plan[c] = {"action": "drop", "missing_pct": round(p, 3)}
        elif p >= flag_above:
            numeric = pd.api.types.is_numeric_dtype(feature_df[c]) and not pd.api.types.is_bool_dtype(feature_df[c])
            plan[c] = {"action": "flag" if numeric else "constant_missing", "missing_pct": round(p, 3)}
    return plan


def resolve_time_column(
    df: pd.DataFrame,
    time_hint: Optional[str],
    supervisor_time: Optional[str],
    schema: Dict[str, Any],
) -> Optional[str]:
    if time_hint and time_hint in df.columns:
        return time_hint
    if supervisor_time and supervisor_time in df.columns:
        return supervisor_time
    for col, summary in schema.items():
        if summary["semantic_type"] == "datetime":
            return col
    return None

_ID_NAME_TOKENS = {"id", "uuid", "guid", "index", "row_number", "rownum"}


def detect_id_like_columns(
    df: pd.DataFrame,
    target_column: Optional[str],
    schema: Dict[str, Any],
) -> List[str]:
    """
    Flags columns that look like row identifiers rather than real features.
    Deliberately conservative: only drops a column when BOTH conditions hold —
      1. the name matches a common ID pattern (id, _id, uuid, guid, index...)
      2. every value in the column is unique (unique_count == row_count)
    Requiring both avoids false positives like a genuine numeric feature that
    happens to be named oddly. Never flags the target column.
    """
    row_count = len(df)
    dropped: List[str] = []
    for col in df.columns:
        if col == target_column or row_count <= 1:
            continue
        lower = str(col).lower().strip()
        name_matches = lower in _ID_NAME_TOKENS or lower.endswith("_id") or lower.endswith("id")
        summary = schema.get(col, {}) if schema else {}
        unique_count = summary.get("unique_count", df[col].nunique(dropna=True))
        fully_unique = unique_count == row_count
        if name_matches and fully_unique:
            dropped.append(col)
    return dropped

def infer_feature_schema(df: pd.DataFrame) -> Dict[str, str]:
    return {col: infer_semantic_type(df[col], col) for col in df.columns}


def get_column_groups(feature_df: pd.DataFrame) -> Dict[str, List[str]]:
    groups = {"numeric": [], "categorical": [], "bool": [], "datetime": [], "text": []}
    for col in feature_df.columns:
        semantic = infer_semantic_type(feature_df[col], col)
        groups[semantic].append(col)
    return groups


def build_training_defaults(feature_df: pd.DataFrame, feature_schema: Dict[str, str]) -> Dict[str, Any]:
    defaults: Dict[str, Any] = {}
    for col in feature_df.columns:
        semantic = feature_schema[col]
        series = feature_df[col]
        if semantic == "numeric":
            defaults[col] = safe_jsonable(pd.to_numeric(series, errors="coerce").median())
        elif semantic == "datetime":
            mode = series.mode(dropna=True)
            defaults[col] = safe_jsonable(mode.iloc[0]) if not mode.empty else None
        else:
            mode = series.astype(object).mode(dropna=True)
            defaults[col] = safe_jsonable(mode.iloc[0]) if not mode.empty else ""
    return defaults


def align_input_dataframe(
    rows: List[Dict[str, Any]],
    feature_columns: List[str],
    feature_schema: Dict[str, str],
    defaults: Dict[str, Any],
) -> Tuple[pd.DataFrame, List[str]]:
    input_df = pd.DataFrame(rows)
    warnings = []

    extra_columns = [col for col in input_df.columns if col not in feature_columns]
    if extra_columns:
        warnings.append(f"Ignored extra input columns: {extra_columns}")

    for col in feature_columns:
        if col not in input_df.columns:
            input_df[col] = defaults.get(col)

    input_df = input_df[feature_columns]

    for col in feature_columns:
        semantic = feature_schema[col]
        if semantic == "numeric":
            input_df[col] = pd.to_numeric(input_df[col], errors="coerce")
            if input_df[col].isna().all():
                input_df[col] = defaults.get(col)
            input_df[col] = input_df[col].fillna(defaults.get(col))
        elif semantic == "datetime":
            input_df[col] = pd.to_datetime(input_df[col], errors="coerce")
            if input_df[col].isna().all() and defaults.get(col) is not None:
                input_df[col] = pd.to_datetime(defaults.get(col), errors="coerce")
            input_df[col] = input_df[col].fillna(pd.to_datetime(defaults.get(col), errors="coerce"))
        elif semantic == "bool":
            input_df[col] = input_df[col].astype("boolean")
            input_df[col] = input_df[col].fillna(defaults.get(col))
        else:
            input_df[col] = input_df[col].fillna(defaults.get(col)).astype(str)

    return input_df, warnings


class _SafeDimReducer(BaseEstimator, TransformerMixin):
    """
    Wraps PCA/TruncatedSVD and clips n_components to what the encoded
    feature matrix actually has at fit() time, instead of the fixed
    min(MAX_PIPELINE_COMPONENTS, 25) this used to be built with.

    Why this exists: `groups` (raw semantic-type column counts, pre-
    encoding) isn't a reliable stand-in for the ColumnTransformer's actual
    output width — onehot encoding can expand a handful of categorical
    columns into far more, but ordinal/frequency encoding or a dataset
    with genuinely few columns (e.g. covid_19_clean_complete.csv, 9
    features post-encoding) can just as easily end up UNDER 25. Requesting
    more components than the fitted matrix has columns (PCA) or than
    n_features - 1 (TruncatedSVD, which requires n_components strictly <
    n_features) raised "n_components(25) must be <= n_features(9)" and
    failed every candidate model in the same training run — see
    training-log errors on baseline/deterministic covid_19 runs.

    Deciding the real cap requires seeing the actual fit-time X, which
    isn't available at pipeline-construction time (_maybe_sparse_reducer is
    called before the ColumnTransformer has run) — hence a wrapper that
    defers the clip to fit() rather than trying to precompute a tighter
    bound from `groups` up front.
    """

    def __init__(self, reducer_cls, requested_n_components: int, random_state: int = RANDOM_STATE):
        self.reducer_cls = reducer_cls
        self.requested_n_components = requested_n_components
        self.random_state = random_state

    def fit(self, X, y=None):
        n_samples, n_features = X.shape[0], X.shape[1]
        if self.reducer_cls is TruncatedSVD:
            # TruncatedSVD requires n_components strictly < n_features.
            safe_n = min(self.requested_n_components, n_features - 1, n_samples)
        else:
            # PCA allows n_components <= min(n_samples, n_features).
            safe_n = min(self.requested_n_components, n_features, n_samples)
        safe_n = max(1, safe_n)
        self._reducer = self.reducer_cls(n_components=safe_n, random_state=self.random_state)
        self._reducer.fit(X)
        self.n_components_used_ = safe_n
        return self

    def transform(self, X):
        return self._reducer.transform(X)

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    def __getattr__(self, name):
        # Delegate fitted attributes (explained_variance_ratio_, components_,
        # singular_values_, etc.) to the wrapped reducer so downstream code
        # that reads them straight off the pipeline's "reducer" step (e.g.
        # explained_variance_ratio_ in the dimensionality-reduction metrics
        # block) keeps working unchanged. __getattr__ only fires when normal
        # attribute lookup fails, so this never shadows fit/transform/etc.
        # above, and raises the same AttributeError a caller would expect
        # if fit() hasn't run yet (self._reducer doesn't exist) or the
        # wrapped reducer genuinely doesn't have `name`.
        reducer = self.__dict__.get("_reducer")
        if reducer is not None and hasattr(reducer, name):
            return getattr(reducer, name)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )


def _maybe_sparse_reducer(groups: Dict[str, List[str]], reducer_name: str):
    has_sparse_like = bool(groups["categorical"] or groups["text"])
    if reducer_name == "passthrough":
        return "passthrough"

    requested = min(MAX_PIPELINE_COMPONENTS, 25)

    if reducer_name == "pca":
        if has_sparse_like:
            return _SafeDimReducer(TruncatedSVD, requested, random_state=RANDOM_STATE)
        return _SafeDimReducer(PCA, requested, random_state=RANDOM_STATE)

    if reducer_name == "svd":
        return _SafeDimReducer(TruncatedSVD, requested, random_state=RANDOM_STATE)

    return "passthrough"


DEFAULT_PREPROCESSING_STRATEGY: Dict[str, Any] = {
    "missing_value_strategy": {"numeric": "median", "categorical": "most_frequent"},
    "outlier_strategy": "clip_iqr",
    "encoding_type": "onehot",
    "scaling_method": "standard",
    "normalization": False,
}


def _build_numeric_imputer(strategy: str):
    if strategy == "knn":
        return KNNImputer(n_neighbors=5, keep_empty_features=True)
    if strategy == "constant":
        # int, not 0.0: sklearn's SimpleImputer refuses an unsafe float64->
        # int64 cast on transform, which crashed every numeric column that's
        # still int64 (e.g. adult.csv's age/hours-per-week) whenever this
        # strategy was picked — most visibly under decision_mode="random",
        # which samples "constant" directly from NUMERIC_IMPUTATION_STRATEGIES
        # (see _random_decision() in supervisor.py). int 0 casts safely into
        # both int64 and float64 columns.
        return SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True)
    if strategy == "mean":
        return SimpleImputer(strategy="mean", keep_empty_features=True)
    return SimpleImputer(strategy="median", keep_empty_features=True)


class CategoryToString(BaseEstimator, TransformerMixin):
    """Casts categorical columns to str (keeping NaN) so integer-coded categories
    behave identically at training time and at prediction time, where
    align_input_dataframe() already casts them to str."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        for c in df.columns:
            col = df[c]
            mask = col.notna()
            out = col.astype(object)
            vals = col.loc[mask]
            if pd.api.types.is_float_dtype(vals) and bool(np.all(np.isclose(vals.to_numpy(dtype=float) % 1, 0))):
                vals = vals.astype("int64")
            out.loc[mask] = vals.astype(str)
            df[c] = out
        return df

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else [], dtype=object)

    def set_output(self, *, transform=None):
        return self


def _build_categorical_imputer(strategy: str):
    if strategy == "constant":
        return SimpleImputer(strategy="constant", fill_value="missing")
    return SimpleImputer(strategy="most_frequent")


def _build_scaler(method: str):
    if method == "minmax":
        return MinMaxScaler()
    if method == "robust":
        return RobustScaler()
    if method == "none":
        return "passthrough"
    return StandardScaler()


def _build_categorical_encoder(encoding_type: str):
    if encoding_type == "ordinal":
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if encoding_type == "frequency":
        return FrequencyEncoder()
    # min_frequency folds very rare categories (e.g. a handful of rows in
    # native_country) into a single "infrequent" bucket instead of giving
    # each its own one-hot column. Without this, a rare category's column
    # can land as all-zero within one random CV fold even though it's not
    # constant across the full dataset — VarianceThreshold on the whole
    # dataset can't catch that, but it was showing up as "Features [N] are
    # constant" / divide-by-zero warnings from f_classif during tuning and
    # the transparency CV pass.
    return OneHotEncoder(handle_unknown="ignore", min_frequency=0.01)


def build_preprocessor(
    feature_df: pd.DataFrame,
    strategy: Optional[Dict[str, Any]] = None,
) -> Tuple[ColumnTransformer, Dict[str, List[str]]]:
    """
    Builds the ColumnTransformer using the supervisor's fine-grained
    preprocessing decisions: missing-value strategy, outlier handling,
    encoding type, and scaling method.
    """
    strategy = {**DEFAULT_PREPROCESSING_STRATEGY, **(strategy or {})}
    missing_cfg = strategy.get("missing_value_strategy") or DEFAULT_PREPROCESSING_STRATEGY["missing_value_strategy"]
    numeric_impute = missing_cfg.get("numeric", "median")
    categorical_impute = missing_cfg.get("categorical", "most_frequent")
    outlier_strategy = strategy.get("outlier_strategy", "clip_iqr")
    encoding_type = strategy.get("encoding_type", "onehot")
    scaling_method = strategy.get("scaling_method", "standard")
    normalization = bool(strategy.get("normalization", False))

    groups = get_column_groups(feature_df)
    transformers: List[Tuple[str, Any, Any]] = []

    # Adaptive missing-value plan (see plan_missing_values). Set
    # strategy["adaptive_missing"]=False to reproduce the old supervisor-only
    # behaviour, e.g. for an ablation.
    mplan = plan_missing_values(feature_df) if strategy.get("adaptive_missing", True) else {}
    drop_cols = {c for c, v in mplan.items() if v["action"] == "drop"}
    for key in ("numeric", "categorical", "bool", "datetime", "text"):
        groups[key] = [c for c in groups[key] if c not in drop_cols]
    flag_cols = [c for c in groups["numeric"] if mplan.get(c, {}).get("action") == "flag"]
    const_cat_cols = {c for c, v in mplan.items() if v["action"] == "constant_missing"}

    if groups["numeric"]:
        numeric_steps = [
            ("imputer", _build_numeric_imputer(numeric_impute)),
        ]
        if outlier_strategy and outlier_strategy != "none":
            numeric_steps.append(("outlier_clip", OutlierClipper(method=outlier_strategy)))
        scaler = _build_scaler(scaling_method)
        if scaler != "passthrough":
            numeric_steps.append(("scaler", scaler))
        if normalization:
            numeric_steps.append(("normalize", Normalizer()))
        numeric_pipe = Pipeline(steps=numeric_steps)
        transformers.append(("numeric", numeric_pipe, groups["numeric"]))
    if flag_cols:
        # Separate branch so OutlierClipper/scalers never touch the 0/1 flags.
        transformers.append(("missing_flags", MissingIndicator(features="all"), flag_cols))

    bool_cols = groups["bool"]
    cat_cols = groups["categorical"] + bool_cols
    forced_const = [c for c in cat_cols if c in const_cat_cols]
    normal_cat = [c for c in cat_cols if c not in const_cat_cols]
    for name, cols_, imputer_strategy in (
        ("categorical", normal_cat, categorical_impute),
        ("categorical_missing_level", forced_const, "constant"),
    ):
        if cols_:
            cat_pipe = Pipeline(
                steps=[
                    ("to_str", CategoryToString()),
                    ("imputer", _build_categorical_imputer(imputer_strategy)),
                    ("encoder", _build_categorical_encoder(encoding_type)),
                ]
            )
            transformers.append((name, cat_pipe, cols_))

    if groups["datetime"]:
        date_pipe = Pipeline(
            steps=[
                ("date_features", DateFeatureExtractor()),
                ("imputer", _build_numeric_imputer(numeric_impute)),
                ("scaler", _build_scaler(scaling_method) if scaling_method != "none" else StandardScaler()),
            ]
        )
        transformers.append(("datetime", date_pipe, groups["datetime"]))

    for text_col in groups["text"]:
        text_pipe = Pipeline(
            steps=[
                ("extract", SingleTextColumnExtractor()),
                ("vectorize", TfidfVectorizer(max_features=MAX_TEXT_FEATURES_PER_COLUMN, ngram_range=(1, 2))),
            ]
        )
        transformers.append((f"text_{text_col}", text_pipe, [text_col]))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor, groups


def _task_has_supervision(task: str) -> bool:
    return task in {
        "binary_classification",
        "multiclass_classification",
        "multilabel_classification",
        "regression",
        "multioutput_regression",
    }


def _task_is_classification(task: str) -> bool:
    return task in {"binary_classification", "multiclass_classification", "multilabel_classification"}


def _task_is_regression(task: str) -> bool:
    return task in {"regression", "multioutput_regression"}


def prepare_supervised_target(task: str, target_series: pd.Series) -> pd.Series | pd.DataFrame:
    if task == "multilabel_classification":
        split_values = (
            target_series.fillna("")
            .astype(str)
            .apply(lambda x: [token.strip() for token in re_split_labels(x) if token.strip()])
        )
        all_labels = sorted({label for labels in split_values for label in labels})
        encoded = pd.DataFrame(0, index=target_series.index, columns=all_labels)
        for idx, labels in split_values.items():
            for label in labels:
                encoded.loc[idx, label] = 1
        return encoded

    if _task_is_classification(task):
        # IMPORTANT: stringify only the non-null values. A blanket
        # `target_series.astype(str)` turns real missing labels (NaN/None)
        # into the *literal string* "nan" — a normal-looking, non-null
        # value — so the `y.notna()` guard in _train_supervised_candidates()
        # (which exists specifically to drop rows with an unusable target
        # before the train/test split) never catches them. Instead they
        # silently survive as their own bogus "nan" class: the model gets
        # trained/scored on "does this row's label happen to be missing?"
        # as if it were a real category, which can dominate the leaderboard
        # metrics whenever a lot of target values are missing (any
        # real-world dataset, not just this one). Preserving actual NaN
        # here lets that existing guard do its job for every column/task.
        mask = target_series.notna()
        result = target_series.astype(object)
        result.loc[mask] = target_series.loc[mask].astype(str)
        result.loc[~mask] = np.nan
        return result
    return pd.to_numeric(target_series, errors="coerce")


def re_split_labels(value: str) -> List[str]:
    import re
    return re.split(r"[,;|]", value)


# Kernel SVMs scale worse than linear/tree models as row count grows —
# beyond this, svc_rbf is skipped by build_candidate_estimators regardless
# of model_families, so it can't silently dominate a run's wall-clock time
# on a mid-size-or-larger dataset.
SVC_MAX_ROWS = 20_000
# Same idea for regression: SVR is also a kernel method (~O(n^2)), and unlike SVC it had no row cap, so a 54k-row set
# (diamonds) would burn its whole fit budget on one candidate. 25k keeps SVR for every dataset up to california_housing
# (20,640 rows) exactly as before and skips it only above that.
SVR_MAX_ROWS = 25_000


def class_weight_coverage(estimators: Dict[str, Any]) -> Dict[str, List[str]]:
    """Which candidates REALLY received class balancing (read from the estimator
    objects, never assumed) and which cannot take it."""
    def _is_balanced(est: Any, depth: int = 0) -> bool:
        if est is None or depth > 3:
            return False
        if str(getattr(est, "class_weight", None)) == "balanced":
            return True
        if getattr(est, "balance_classes", False) is True:
            return True
        if str(getattr(est, "auto_class_weights", None)) == "Balanced":
            return True
        try:
            params = est.get_params(deep=False)
        except Exception:
            return False
        if str(params.get("auto_class_weights")) == "Balanced":
            return True
        return any(_is_balanced(v, depth + 1) for v in params.values() if hasattr(v, "get_params"))
    applied = [n for n, e in estimators.items() if _is_balanced(e)]
    return {"applied": applied, "not_applied": [n for n in estimators if n not in applied]}


def build_candidate_estimators(
    task: str,
    model_families: List[str],
    imbalance_handling: str = "none",
    selected_models: Optional[List[str]] = None,
    n_rows: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Builds the candidate model dict for a task.

    `model_families` (e.g. ["tree_models"]) controls the coarse Auto-mode
    filtering, same as before. `selected_models`, when non-empty, is an
    additional exact-key filter (e.g. ["random_forest", "xgboost"]) used by
    Manual mode so the user trains only the specific models they picked —
    it composes with model_families rather than replacing it, so passing
    an empty model_families list (meaning "all families") plus an explicit
    selected_models list trains exactly those models and nothing else.
    """
    families = set(model_families or [])
    estimators: Dict[str, Any] = {}
    use_class_weight = imbalance_handling == "class_weight_balanced"
    cw = "balanced" if use_class_weight else None

    def wants(*family_names: str) -> bool:
        if not families:
            return True
        return any(name in families for name in family_names)

    if task in {"binary_classification", "multiclass_classification"}:
        if wants("linear_models"):
            estimators["logistic_regression"] = LogisticRegression(max_iter=1200, random_state=RANDOM_STATE, class_weight=cw)
        if wants("tree_models"):
            estimators["decision_tree"] = DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight=cw)
            estimators["random_forest"] = RandomForestClassifier(
                # n_jobs=TRAINING_INNER_MODEL_N_JOBS, not -1 and not a flat 1:
                # the outer tuning search (HalvingRandomSearchCV /
                # joblib.parallel_backend, see fit_n_jobs below) already
                # parallelizes across CV folds and candidates using its own
                # share of TRAINING_CPU_CAP. Letting each individual RF fit
                # ALSO claim every core would nest two layers of "-1 = use
                # everything", which multiplies rather than adds and was the
                # original cause of fits blowing past their timeout budget —
                # but pinning this at a flat 1 (giving the whole cap to the
                # outer layer alone) measurably slowed fits down instead of
                # speeding them up. TRAINING_INNER_MODEL_N_JOBS is this
                # layer's balanced share of the same cap.
                n_estimators=250, random_state=RANDOM_STATE, n_jobs=TRAINING_INNER_MODEL_N_JOBS, class_weight=cw,
            )
            estimators["gradient_boosting"] = GradientBoostingClassifier(random_state=RANDOM_STATE)
            # AdaBoostClassifier has no class_weight param of its own — it
            # delegates to its base estimator, so class_weight is threaded
            # through there instead, same imbalance-handling semantics as
            # every other classifier in this block.
            estimators["adaboost"] = AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE, class_weight=cw),
                n_estimators=150,
                random_state=RANDOM_STATE,
            )
        if wants("kernel_models"):
            # SVC(probability=True) runs an internal 5-fold Platt calibration
            # on every single .fit() call — invisible in profiling as "SVC"
            # but actually 5x the fit cost of the model itself, and it
            # multiplies again with every outer CV fold (tuning search,
            # transparency pass). CalibratedClassifierCV gives the same
            # predict_proba() behaviour with an explicit, cheaper fold count.
            # Kernel SVMs also scale worse than roughly O(n^2) with row
            # count, so above SVC_MAX_ROWS we skip it rather than let one
            # candidate dominate the whole run's wall-clock time.
            if n_rows is None or n_rows <= SVC_MAX_ROWS:
                estimators["svc_rbf"] = CalibratedClassifierCV(
                    SVC(random_state=RANDOM_STATE, class_weight=cw),
                    method="sigmoid",
                    cv=3,
                )
            estimators["knn"] = KNeighborsClassifier()
        if wants("neural_models"):
            estimators["mlp"] = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=RANDOM_STATE)
        if LabelEncodingXGBClassifier and wants("tree_models"):
            estimators["xgboost"] = LabelEncodingXGBClassifier(
                balance_classes=use_class_weight,
                n_estimators=250,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                # XGBoost manages its own thread pool, independent of joblib's
                # ambient backend/n_jobs context — it defaults to every core
                # if not set explicitly, same nested-oversubscription risk as
                # RandomForest above. TRAINING_INNER_MODEL_N_JOBS, not a flat
                # 1 — see the random_forest comment for why.
                n_jobs=TRAINING_INNER_MODEL_N_JOBS,
            )
        if LGBMClassifier and wants("tree_models"):
            # LightGBM, like XGBoost, runs its own thread pool — see the
            # random_forest comment above for why this isn't a flat 1.
            estimators["lightgbm"] = LGBMClassifier(random_state=RANDOM_STATE, class_weight=cw, n_jobs=TRAINING_INNER_MODEL_N_JOBS)
        if CatBoostClassifier and wants("tree_models"):
            # CatBoost defaults to detecting and using every core itself,
            # same nested-oversubscription risk as the others — see the
            # random_forest comment above for why this isn't a flat 1.
            estimators["catboost"] = CatBoostClassifier(
                verbose=0, random_state=RANDOM_STATE, thread_count=TRAINING_INNER_MODEL_N_JOBS,
                # No catboost_info/ writes: concurrent CV threads all write the same folder each
                # iteration, which can stall fits badly on Windows. 300 iterations, not the 1000 default.
                allow_writing_files=False, iterations=300,
                **({"auto_class_weights": "Balanced"} if use_class_weight else {}),
            )

    elif task == "multilabel_classification":
        if wants("linear_models"):
            estimators["ovr_logistic_regression"] = OneVsRestClassifier(
                LogisticRegression(max_iter=1200, random_state=RANDOM_STATE)
            )
        if wants("tree_models"):
            estimators["ovr_random_forest"] = OneVsRestClassifier(
                # TRAINING_INNER_MODEL_N_JOBS on the inner RF — see the random_forest comment above.
                RandomForestClassifier(n_estimators=250, random_state=RANDOM_STATE, n_jobs=TRAINING_INNER_MODEL_N_JOBS)
            )

    elif task == "regression":
        if wants("linear_models"):
            estimators["linear_regression"] = LinearRegression()
            estimators["ridge"] = Ridge(random_state=RANDOM_STATE)
            estimators["lasso"] = Lasso(random_state=RANDOM_STATE, max_iter=10000, tol=1e-3, selection="random")
            estimators["elasticnet"] = ElasticNet(random_state=RANDOM_STATE, max_iter=10000, tol=1e-3, selection="random")
        if wants("tree_models"):
            estimators["decision_tree_regressor"] = DecisionTreeRegressor(random_state=RANDOM_STATE)
            estimators["random_forest_regressor"] = RandomForestRegressor(
                # TRAINING_INNER_MODEL_N_JOBS — see the random_forest
                # classifier comment above; this is the estimator that was
                # actually timing out in practice, since the outer search's
                # n_jobs=-1 was originally stacking with this one's n_jobs=-1.
                n_estimators=250,
                random_state=RANDOM_STATE,
                n_jobs=TRAINING_INNER_MODEL_N_JOBS,
            )
            estimators["gradient_boosting_regressor"] = GradientBoostingRegressor(random_state=RANDOM_STATE)
            estimators["adaboost_regressor"] = AdaBoostRegressor(n_estimators=150, random_state=RANDOM_STATE)
        if wants("kernel_models"):
            if n_rows is None or n_rows <= SVR_MAX_ROWS:
                estimators["svr"] = SVR()
            estimators["knn_regressor"] = KNeighborsRegressor()
        if wants("neural_models"):
            estimators["mlp_regressor"] = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=350, random_state=RANDOM_STATE)
        if XGBRegressor and wants("tree_models"):
            estimators["xgboost_regressor"] = XGBRegressor(
                n_estimators=250,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=RANDOM_STATE,
                # See the xgboost classifier comment above.
                n_jobs=TRAINING_INNER_MODEL_N_JOBS,
            )
        if LGBMRegressor and wants("tree_models"):
            estimators["lightgbm_regressor"] = LGBMRegressor(random_state=RANDOM_STATE, n_jobs=TRAINING_INNER_MODEL_N_JOBS)
        if CatBoostRegressor and wants("tree_models"):
            estimators["catboost_regressor"] = CatBoostRegressor(
                verbose=0, random_state=RANDOM_STATE, thread_count=TRAINING_INNER_MODEL_N_JOBS,
                allow_writing_files=False, iterations=300,
            )

    elif task == "multioutput_regression":
        estimators["multioutput_ridge"] = MultiOutputRegressor(Ridge(random_state=RANDOM_STATE))
        estimators["multioutput_random_forest"] = MultiOutputRegressor(
            # TRAINING_INNER_MODEL_N_JOBS on the inner RF — see the random_forest comment above.
            RandomForestRegressor(n_estimators=250, random_state=RANDOM_STATE, n_jobs=TRAINING_INNER_MODEL_N_JOBS)
        )

    elif task == "clustering":
        for k in DEFAULT_CLUSTER_CANDIDATES:
            estimators[f"kmeans_{k}"] = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
            estimators[f"agglomerative_{k}"] = AgglomerativeClustering(n_clusters=k)
        estimators["dbscan"] = DBSCAN()

    elif task == "anomaly_detection":
        estimators["isolation_forest"] = IsolationForest(random_state=RANDOM_STATE, contamination="auto")
        estimators["one_class_svm"] = OneClassSVM(nu=0.05)

    elif task == "dimensionality_reduction":
        estimators["pca"] = "pca"
        estimators["svd"] = "svd"

    if selected_models:
        wanted = set(selected_models)
        estimators = {name: est for name, est in estimators.items() if name in wanted}

    return estimators


def _safe_score(raw_score_func, X, y):
    """Shared body for _safe_f_classif/_safe_f_regression below.

    f_classif/f_regression compute an F-statistic as
    (between-group variance) / (within-group variance). When a column is
    constant (zero variance) — which can happen even on a perfectly fine
    dataset, e.g. a PolynomialFeatures interaction term that happens to be
    all-zero within one CV fold's training split — that division is 0/0,
    which numpy turns into NaN plus a "Features [N] are constant" UserWarning
    and an "invalid value encountered in divide" RuntimeWarning. Neither
    warning indicates anything is broken: SelectKBest already treats NaN
    scores as "worst possible" and drops the column. Left alone, though,
    every single CV fold during hyperparameter tuning re-triggers both
    warnings, which is what floods the logs.

    This suppresses those two specific warnings at the point they're raised
    (rather than letting them propagate through Python's global warnings
    filter thousands of times) and replaces any resulting NaN/Inf score with
    0.0 — an explicit, correct "no information" score for a constant column,
    rather than a NaN that has to be handled implicitly.

    IMPORTANT: _safe_f_classif/_safe_f_regression below MUST be plain
    module-level functions (not closures returned by a factory). joblib/
    pickle serialize a function by its module + qualified name and re-import
    it on the worker process — a nested `def _wrapped(...)` defined inside
    another function has a qualname like
    "_safe_score_func.<locals>._wrapped", which doesn't exist as an
    importable attribute of the module, so pickling it raises
    "Can't pickle ...: it's not found as graph.workflow.<locals>._wrapped".
    That only surfaces once something tries to pickle the estimator (e.g.
    RandomizedSearchCV/joblib's multiprocessing backend during
    hyperparameter tuning), which is why this can look fine in a quick
    smoke test and only blow up during real tuning.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r"Features .* are constant\.", category=UserWarning
        )
        warnings.filterwarnings(
            "ignore", message=r"invalid value encountered in divide", category=RuntimeWarning
        )
        scores, p_values = raw_score_func(X, y)
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    p_values = np.nan_to_num(p_values, nan=1.0, posinf=1.0, neginf=1.0)
    return scores, p_values


def _safe_f_classif(X, y):
    return _safe_score(f_classif, X, y)


def _safe_f_regression(X, y):
    return _safe_score(f_regression, X, y)


def build_feature_selector(
    task: str,
    feature_selection_plan: Optional[Dict[str, Any]],
    max_available_features: Optional[int] = None,
) -> Any:
    """Builds the feature-selection step decided by the supervisor.

    `max_available_features`, when provided, is an upper bound on how many
    features SelectKBest could possibly choose from (e.g. the number of raw
    feature columns under frequency/ordinal encoding, where encoding doesn't
    change the column count). If the supervisor's requested `k` exceeds
    that bound, it's clamped here — without this, a plan like {"method":
    "select_k_best", "k": 35} against a 14-feature dataset would silently
    become a no-op (sklearn just keeps every feature) while the plan/report
    still claims "top 35", which is misleading about what actually happened.
    Callers that clamp should also update the state's feature_selection_plan
    and log a hard_correction so the report reflects the real k used.
    """
    plan = feature_selection_plan or {}
    if not plan.get("enabled"):
        return "passthrough"

    method = plan.get("method", "variance_threshold")
    k = int(plan.get("k", 20) or 20)
    if k > 0 and max_available_features is not None and max_available_features > 0:
        k = min(k, max_available_features)

    if method == "select_k_best":
        # Use the warning-suppressing wrappers instead of raw f_classif/
        # f_regression — see _safe_score_func() above for why.
        score_func = _safe_f_classif if task in {
            "binary_classification", "multiclass_classification", "multilabel_classification",
        } else _safe_f_regression
        return SelectKBest(score_func=score_func, k="all" if k <= 0 else k)

    return "passthrough"  # variance_threshold is already applied as a separate pipeline step


LOG_TARGET_SKEW_THRESHOLD = 1.0
# SelectKBest uses univariate (ANOVA F) scores, which are blind to interactions
# and can drop features that trees would use. Tree / boosting models are
# therefore trained on the full feature set unless this is set to "true".
FEATURE_SELECTION_FOR_TREES = os.getenv("AUTOML_FEATURE_SELECTION_FOR_TREES", "false").lower() == "true"
# Floor on random-search trials for small datasets (<= 10k training rows).
TUNING_MIN_TRIALS = int(os.getenv("AUTOML_TUNING_MIN_TRIALS", "12"))


class LogTargetPipeline(Pipeline):
    """Pipeline that fits on log1p(y) and returns predictions in ORIGINAL units.

    Same constructor and step names as sklearn's Pipeline, so `model__param`
    tuning names, clone(), feature-importance extraction and pickling all keep
    working. Every metric is computed on expm1(predictions) vs the raw target,
    so RMSE/MAE/R2 remain directly comparable with non-transformed runs.
    Only used for regression with a non-negative target (see
    _should_log_transform_target).
    """

    # A diverging trial (untuned MLP, polynomial features + linear model) can emit log-space
    # predictions >= ~710, where expm1 overflows to inf and RMSE/R2 then raise on non-finite
    # input. Bound the back-transform to a generous margin above the training maximum.
    # (A flat clip at 700 would not be enough: squaring ~1e304 in RMSE overflows again.)
    _LOG_PRED_MARGIN = 10.0

    def fit(self, X, y=None, **params):
        y_log = np.log1p(np.asarray(y, dtype=float))
        finite = y_log[np.isfinite(y_log)]
        self.log_y_max_ = float(finite.max()) if finite.size else 0.0
        return super().fit(X, y_log, **params)

    def predict(self, X, **params):
        raw = np.asarray(super().predict(X, **params), dtype=float)
        upper = getattr(self, "log_y_max_", 700.0) + self._LOG_PRED_MARGIN
        return np.expm1(np.clip(raw, None, min(upper, 700.0)))  # NaN stays NaN


def _should_log_transform_target(task: str, y_train, enabled: bool = True):
    """Data-grounded rule: log1p the target only for regression when it is
    non-negative and clearly right-skewed on the TRAINING split."""
    if not enabled or task != "regression" or not isinstance(y_train, pd.Series):
        return False, None
    yy = pd.to_numeric(y_train, errors="coerce").dropna()
    if len(yy) < 30 or float(yy.min()) < 0:
        return False, None
    skew = float(yy.skew())
    return skew > LOG_TARGET_SKEW_THRESHOLD, round(skew, 3)


def build_pipeline(
    preprocessor: ColumnTransformer,
    estimator: Any,
    reducer: Any = "passthrough",
    *,
    polynomial_features: Optional[Dict[str, Any]] = None,
    feature_selector: Any = "passthrough",
    log_target: bool = False,
) -> Pipeline:
    steps = [
        ("preprocessor", preprocessor),
        ("variance_filter", VarianceThreshold()),
    ]

    poly_cfg = polynomial_features or {}
    if poly_cfg.get("enabled"):
        degree = int(poly_cfg.get("degree", 2) or 2)
        steps.append((
            "polynomial_features",
            PolynomialFeatures(degree=degree, interaction_only=False, include_bias=False),
        ))
        # PolynomialFeatures can generate interaction/power terms that are
        # constant within a given CV fold's training split even when none of
        # the original features are (e.g. a product of two mostly-zero
        # columns). The earlier "variance_filter" step only saw the
        # pre-polynomial columns, so it can't catch these. Re-run
        # VarianceThreshold here to drop them before they ever reach
        # feature_selection/SelectKBest — this is what was producing the
        # "Features [N] are constant" / divide-by-zero warnings from
        # f_classif/f_regression during tuning.
        steps.append(("post_polynomial_variance_filter", VarianceThreshold()))

    if feature_selector != "passthrough" and feature_selector is not None:
        steps.append(("feature_selection", feature_selector))

    if reducer != "passthrough":
        steps.append(("reducer", reducer))

    steps.append(("model", estimator))

    return (LogTargetPipeline if log_target else Pipeline)(steps=steps)


# ── Group B: Model Comparison Table support ───────────────────────────────
FEATURE_IMPORTANCE_TOP_N = 10


def _pre_model_names(pipeline: "Pipeline") -> List[str]:
    try:
        return [str(n) for n in Pipeline(steps=pipeline.steps[:-1]).get_feature_names_out()]
    except Exception:
        return []


def _source_column(name: str, feature_columns: List[str]) -> str:
    """Map a post-encoding feature name (e.g. 'categorical__Course_9500') back to
    the raw column it came from ('Course'). Exact matches win; otherwise the
    longest raw column name that prefixes the encoded name, so one-hot dummies of
    the same column are reported as one feature instead of being fragmented."""
    raw = str(name)
    if "__" in raw:
        branch, rest = raw.split("__", 1)
    else:
        branch, rest = "", raw
    if rest in feature_columns:
        return rest
    if branch.startswith("categorical") or branch.startswith("missing_flags") or not branch:
        best = ""
        for c in feature_columns:
            c = str(c)
            if rest.startswith(c + "_") and len(c) > len(best):
                best = c
        if best:
            return best
    return rest


def _group_by_source(names: List[str], values, feature_columns: List[str]) -> Dict[str, float]:
    grouped: Dict[str, float] = {}
    for n, v in zip(names, values):
        k = _source_column(n, feature_columns)
        grouped[k] = grouped.get(k, 0.0) + float(v)
    return grouped


def _extract_feature_importance(
    pipeline: "Pipeline", feature_columns: List[str], top_n: int = FEATURE_IMPORTANCE_TOP_N,
    X_ref: Optional[pd.DataFrame] = None,
) -> Dict[str, float]:
    """
    Top-N feature importance as each feature's share of the total, grouped back
    to the RAW column (one-hot dummies are summed, so 'Course' is one bar, not
    dozens of 'Course_xxxx' fragments).

    - Tree/boosting models: `.feature_importances_`.
    - Linear models: |standardized coefficient| (coef * std of the transformed
      feature on X_ref), so magnitudes are comparable across features. Pass the
      training split as X_ref. Without X_ref the raw coefficient is used.
    Returns {} for kernel/neural/KNN models. Never raises.
    """
    try:
        estimator = pipeline.named_steps.get("model")
    except Exception:
        return {}
    if estimator is None:
        return {}

    values = None
    names = _pre_model_names(pipeline)
    if hasattr(estimator, "feature_importances_"):
        try:
            values = np.abs(np.asarray(estimator.feature_importances_, dtype=float)).ravel()
        except Exception:
            return {}
    elif hasattr(estimator, "coef_"):
        try:
            coef = np.atleast_2d(np.asarray(estimator.coef_, dtype=float))
            if X_ref is not None:
                std = _transformed_std(pipeline, X_ref)
                if std is not None and std.size == coef.shape[1]:
                    coef = coef * std
            values = np.abs(coef).mean(axis=0)
        except Exception:
            return {}
    if values is None or values.size == 0:
        return {}

    if len(names) != values.size:
        names = list(feature_columns) if len(feature_columns) == values.size else [f"feature_{i}" for i in range(values.size)]

    grouped = _group_by_source(names, values, [str(c) for c in feature_columns])
    total = sum(abs(v) for v in grouped.values())
    if total > 0:
        grouped = {k: v / total for k, v in grouped.items()}
    pairs = sorted(grouped.items(), key=lambda p: abs(p[1]), reverse=True)
    return {name: round(float(val), 6) for name, val in pairs[:top_n]}


def _transformed_std(pipeline: "Pipeline", X_ref) -> Optional[np.ndarray]:
    try:
        Xt = Pipeline(steps=pipeline.steps[:-1]).transform(X_ref)
        if hasattr(Xt, "toarray"):
            Xt = Xt.toarray()
        return np.asarray(Xt, dtype=float).std(axis=0)
    except Exception:
        return None


def _extract_linear_coefficients(
    pipeline: "Pipeline", feature_columns: List[str], class_labels=None,
    X_ref: Optional[pd.DataFrame] = None, top_n: int = 8,
) -> Optional[Dict[str, Any]]:
    """Signed standardized coefficients for linear models, per class when
    multiclass, so the report can say which direction each feature pushes a
    class instead of 'this model does not expose feature importances'."""
    try:
        estimator = pipeline.named_steps.get("model")
        if estimator is None or not hasattr(estimator, "coef_"):
            return None
        coef = np.atleast_2d(np.asarray(estimator.coef_, dtype=float))
        names = _pre_model_names(pipeline)
        if len(names) != coef.shape[1]:
            return None
        if X_ref is not None:
            std = _transformed_std(pipeline, X_ref)
            if std is not None and std.size == coef.shape[1]:
                coef = coef * std
        labels = list(class_labels) if class_labels is not None else []
        if coef.shape[0] == 1:
            keys = ["coefficient"]
        elif len(labels) == coef.shape[0]:
            keys = [str(l) for l in labels]
        else:
            keys = [f"class_{i}" for i in range(coef.shape[0])]
        per_class = {}
        for key, row in zip(keys, coef):
            order = np.argsort(-np.abs(row))[:top_n]
            per_class[key] = {names[i].split("__", 1)[-1]: round(float(row[i]), 4) for i in order}
        return {"kind": "standardized_coefficients", "per_class": per_class}
    except Exception:
        return None


def _estimate_model_size_bytes(pipeline: "Pipeline") -> Optional[int]:
    """
    Serialized size of the fitted pipeline in bytes, via the same joblib
    dump used for the real artifact bundle (see joblib.dump(bundle, ...)
    later in this file) — a proxy for "memory footprint" in the Model
    Comparison Table, since sklearn/xgboost/lightgbm estimators don't
    expose an in-memory size directly. Computed once per trained candidate
    right after fitting; returns None on any failure rather than breaking
    evaluation for the rest of the leaderboard.

    Cost note: this serializes every trained candidate once (not just the
    eventual winner), so for a run with many large ensemble models this
    adds some evaluation-time overhead on top of the artifact bundle dump
    the winner already pays for. Acceptable at this app's current model
    counts/dataset sizes; revisit (e.g. skip beyond N candidates, or
    estimate via sys.getsizeof on the raw params instead) if that changes.
    """
    try:
        import io
        buf = io.BytesIO()
        joblib.dump(pipeline, buf)
        return buf.tell()
    except Exception:
        return None


def compute_supervised_metrics(task: str, y_true, y_pred, y_proba=None) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    if task in {"binary_classification", "multiclass_classification"}:
        # Use 'macro' for BOTH tasks so that precision/recall/f1 work correctly
        # when y_true contains string labels (e.g. 'M'/'B', 'cat'/'dog').
        # sklearn ≥ 1.3 raises ValueError when average='binary' and pos_label=1
        # (the default) is not present in the label set.  Macro-average is
        # NOT equivalent to average="binary" (it is the mean of both classes' scores);
        # it is label-agnostic and always safe. Positive-class scores are added below
        # as f1_pos / precision_pos / recall_pos.
        average = "macro"
        # AUTOML_BINARY_AVERAGING: "positive" (default) -> for BINARY tasks the headline precision/recall/f1 are the
        # POSITIVE-CLASS scores, i.e. the same quantity the tuning scorer (_sklearn_scoring_for_task) optimises, so tuning,
        # ranking and reporting agree. Macro versions are always kept as *_macro. "macro" = legacy behaviour
        # (headline = macro, which disagreed with the pos-label tuning scorer); use it only to re-analyse old CSVs.
        _binary_avg = os.environ.get("AUTOML_BINARY_AVERAGING", "positive")
        metrics["accuracy"] = round(float(accuracy_score(y_true, y_pred)), 6)
        metrics["precision"] = round(float(precision_score(y_true, y_pred, average=average, zero_division=0)), 6)
        metrics["recall"] = round(float(recall_score(y_true, y_pred, average=average, zero_division=0)), 6)
        key = "f1" if task == "binary_classification" else "f1_macro"
        metrics[key] = round(float(f1_score(y_true, y_pred, average=average, zero_division=0)), 6)
        if task == "binary_classification":
            # NOTE: for binary tasks, "precision"/"recall"/"f1" above are MACRO averages
            # (mean over both classes) — NOT the minority/positive-class scores, and not
            # equal to average="binary". On imbalanced data they look much better than
            # the positive-class numbers (e.g. bank-marketing: macro F1 0.78 vs
            # positive-class F1 0.63). Expose the explicit versions alongside, using the
            # same positive-label convention as _sklearn_scoring_for_task (the
            # sorted-greater label), so tuning and reporting agree.
            try:
                _cls = sorted(pd.unique(pd.Series(y_true).dropna()).tolist())
                metrics["f1_macro"] = metrics["f1"]
                metrics["precision_macro"] = metrics["precision"]
                metrics["recall_macro"] = metrics["recall"]
                metrics["balanced_accuracy"] = round(float(balanced_accuracy_score(y_true, y_pred)), 6)
                if len(_cls) == 2:
                    _pos = _cls[-1]
                    metrics["precision_pos"] = round(float(precision_score(y_true, y_pred, pos_label=_pos, average="binary", zero_division=0)), 6)
                    metrics["recall_pos"] = round(float(recall_score(y_true, y_pred, pos_label=_pos, average="binary", zero_division=0)), 6)
                    metrics["f1_pos"] = round(float(f1_score(y_true, y_pred, pos_label=_pos, average="binary", zero_division=0)), 6)
                    if _binary_avg != "macro":
                        metrics["precision"], metrics["recall"], metrics["f1"] = (
                            metrics["precision_pos"], metrics["recall_pos"], metrics["f1_pos"])
            except Exception:
                pass
        if task == "binary_classification" and y_proba is not None:
            try:
                if hasattr(y_proba, "shape") and len(y_proba.shape) == 2 and y_proba.shape[1] >= 2:
                    # sklearn sorts classes_ alphabetically, so column 1 is the
                    # "greater" label (e.g. 'M' > 'B').  roc_auc_score in sklearn
                    # ≥ 1.3 accepts string labels and infers pos_label automatically.
                    metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_proba[:, 1])), 6)
                    # PR-AUC is far more informative than ROC-AUC on rare-positive targets.
                    _classes = sorted(pd.unique(pd.Series(y_true).dropna()).tolist())
                    if len(_classes) == 2:
                        metrics["pr_auc"] = round(float(average_precision_score(
                            (pd.Series(y_true).values == _classes[-1]).astype(int), y_proba[:, 1])), 6)
            except Exception:
                pass

        if task == "multiclass_classification":
            # Accuracy alone hides weak minority classes; balanced accuracy is the
            # mean per-class recall. One-vs-rest macro AUC needs probabilities.
            try:
                metrics["balanced_accuracy"] = round(float(balanced_accuracy_score(y_true, y_pred)), 6)
            except Exception:
                pass
            try:
                if y_proba is not None and hasattr(y_proba, "shape") and len(y_proba.shape) == 2 and y_proba.shape[1] >= 3:
                    _cls = sorted(pd.unique(pd.Series(y_true).dropna()).tolist())
                    if len(_cls) == y_proba.shape[1]:
                        metrics["roc_auc_ovr"] = round(float(roc_auc_score(
                            y_true, y_proba, multi_class="ovr", average="macro", labels=_cls)), 6)
            except Exception:
                pass

    elif task == "multilabel_classification":
        metrics["precision"] = round(float(precision_score(y_true, y_pred, average="micro", zero_division=0)), 6)
        metrics["recall"] = round(float(recall_score(y_true, y_pred, average="micro", zero_division=0)), 6)
        metrics["f1_micro"] = round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 6)

    elif task in {"regression", "multioutput_regression"}:
        metrics["mae"] = round(float(mean_absolute_error(y_true, y_pred)), 6)
        metrics["mse"] = round(float(mean_squared_error(y_true, y_pred)), 6)
        metrics["rmse"] = round(float(math.sqrt(metrics["mse"])), 6)
        metrics["r2"] = round(float(r2_score(y_true, y_pred)), 6)

    return metrics


def per_class_metrics_from_confusion(cm, labels) -> List[Dict[str, Any]]:
    """Per-class precision / recall / F1 / support from a confusion matrix
    (rows = true class, columns = predicted class). Stored for EVERY model so
    the report can compare the recommended model on the weak class, not only
    the top-ranked one."""
    arr = np.asarray(cm, dtype=float)
    rows: List[Dict[str, Any]] = []
    for i, lab in enumerate(labels):
        tp = arr[i, i]
        col_sum, row_sum = arr[:, i].sum(), arr[i, :].sum()
        prec = tp / col_sum if col_sum else 0.0
        rec = tp / row_sum if row_sum else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        rows.append({"class": str(lab), "precision": round(float(prec), 3), "recall": round(float(rec), 3),
                     "f1": round(float(f1), 3), "support": int(row_sum)})
    return rows


EVAL_DATA_MAX_POINTS = 400


def build_candidate_eval_data(
    task: str,
    y_true,
    y_pred,
    y_proba=None,
    feature_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Build a small JSON-ready bundle of test-set predictions for ONE trained
    candidate, so the frontend can render a customizable chart (any field on
    X, any field on Y) per model - not just the single best model.
    """
    n_total = len(y_true) if hasattr(y_true, "__len__") else 0
    if n_total == 0:
        return {"n": 0}

    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    # CatBoost's predict() returns shape (n, 1). np.concatenate([y_true, y_pred])
    # below then fails on the dimension mismatch and the confusion matrix was
    # silently dropped for that model. Flatten single-column predictions.
    if task != "multilabel_classification" and y_pred_arr.ndim > 1 and y_pred_arr.shape[-1] == 1:
        y_pred_arr = y_pred_arr.reshape(-1)
    if task != "multilabel_classification" and y_true_arr.ndim > 1 and y_true_arr.shape[-1] == 1:
        y_true_arr = y_true_arr.reshape(-1)

    if n_total > EVAL_DATA_MAX_POINTS:
        rng = np.random.RandomState(42)
        sample_idx = np.sort(rng.choice(n_total, size=EVAL_DATA_MAX_POINTS, replace=False))
    else:
        sample_idx = np.arange(n_total)

    y_true_s = y_true_arr[sample_idx]
    y_pred_s = y_pred_arr[sample_idx]

    eval_data: Dict[str, Any] = {
        "n": int(n_total),
        "index": sample_idx.tolist(),
        "y_true": y_true_s.tolist(),
        "y_pred": y_pred_s.tolist(),
    }

    is_classification = task in {
        "binary_classification",
        "multiclass_classification",
        "multilabel_classification",
    }
    is_regression = task in {"regression", "multioutput_regression"}

    if is_regression:
        try:
            residuals = y_true_s.astype(float) - y_pred_s.astype(float)
            eval_data["residuals"] = np.round(residuals, 6).tolist()
            eval_data["abs_error"] = np.round(np.abs(residuals), 6).tolist()
        except Exception:
            pass

    if is_classification:
        try:
            eval_data["correct"] = (y_true_arr == y_pred_arr)[sample_idx].tolist()
        except Exception:
            pass
        try:
            labels = sorted(pd.unique(np.concatenate([y_true_arr, y_pred_arr])).tolist())
            cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
            eval_data["confusion_matrix"] = cm.tolist()
            eval_data["class_labels"] = [str(l) for l in labels]
            eval_data["per_class_metrics"] = per_class_metrics_from_confusion(cm, labels)
        except Exception:
            pass
        if task == "binary_classification" and y_proba is not None:
            try:
                if hasattr(y_proba, "shape") and len(y_proba.shape) == 2 and y_proba.shape[1] >= 2:
                    pos_label = sorted(pd.unique(y_true_arr).tolist())[-1]
                    fpr, tpr, _ = roc_curve(y_true_arr, y_proba[:, 1], pos_label=pos_label)
                    idx = np.linspace(0, len(fpr) - 1, min(60, len(fpr)), dtype=int)
                    eval_data["roc"] = {
                        "fpr": np.round(fpr[idx], 6).tolist(),
                        "tpr": np.round(tpr[idx], 6).tolist(),
                        "auc": round(float(roc_auc_score(y_true_arr, y_proba[:, 1])), 6),
                    }
            except Exception:
                pass

    if feature_df is not None:
        try:
            numeric_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()[:8]
            if numeric_cols:
                feat_block = feature_df.iloc[sample_idx][numeric_cols]
                eval_data["features"] = {
                    col: np.round(feat_block[col].to_numpy(dtype=float), 6).tolist()
                    for col in numeric_cols
                }
        except Exception:
            pass

    return eval_data


def select_primary_metric(
    task: str, metrics: Dict[str, float], metrics_plan: Optional[List[str]] = None
) -> Tuple[str, float]:
    # metrics_plan is goal-ordered (see supervisor.py's _deterministic_fallback_decision
    # metrics_map reordering, and the training-plan LLM's "metrics" field) — when the
    # user's stated goal names a metric (e.g. "maximize recall"), that metric is moved
    # to the front of metrics_plan. Honoring that order here is what makes the stated
    # goal actually drive which candidate wins, gets tuned for, and gets reported as
    # best — previously this function ignored metrics_plan entirely and always used the
    # static per-task default below, so a goal like "maximize recall" only ever showed
    # up as an advisory note (see _recall_precision_goal_note in model_recommender.py)
    # and never changed the actual ranking/tuning/selection.
    if metrics_plan:
        for candidate_metric in metrics_plan:
            if candidate_metric in metrics:
                return candidate_metric, metrics[candidate_metric]
    metric_name = PRIMARY_METRIC_BY_TASK.get(task)
    if metric_name in metrics:
        return metric_name, metrics[metric_name]
    if metrics:
        key = next(iter(metrics.keys()))
        return key, metrics[key]
    return "score", float("-inf")
MODEL_IMPORT_MAP: Dict[str, Tuple[str, str]] = {
    "logistic_regression": ("from sklearn.linear_model import LogisticRegression", "LogisticRegression"),
    "decision_tree": ("from sklearn.tree import DecisionTreeClassifier", "DecisionTreeClassifier"),
    "random_forest": ("from sklearn.ensemble import RandomForestClassifier", "RandomForestClassifier"),
    "gradient_boosting": ("from sklearn.ensemble import GradientBoostingClassifier", "GradientBoostingClassifier"),
    "adaboost": ("from sklearn.ensemble import AdaBoostClassifier", "AdaBoostClassifier"),
    "svc_rbf": ("from sklearn.svm import SVC", "SVC"),
    "knn": ("from sklearn.neighbors import KNeighborsClassifier", "KNeighborsClassifier"),
    "mlp": ("from sklearn.neural_network import MLPClassifier", "MLPClassifier"),
    "xgboost": ("from xgboost import XGBClassifier", "XGBClassifier"),
    "lightgbm": ("from lightgbm import LGBMClassifier", "LGBMClassifier"),
    "catboost": ("from catboost import CatBoostClassifier", "CatBoostClassifier"),
    "linear_regression": ("from sklearn.linear_model import LinearRegression", "LinearRegression"),
    "ridge": ("from sklearn.linear_model import Ridge", "Ridge"),
    "lasso": ("from sklearn.linear_model import Lasso", "Lasso"),
    "elasticnet": ("from sklearn.linear_model import ElasticNet", "ElasticNet"),
    "decision_tree_regressor": ("from sklearn.tree import DecisionTreeRegressor", "DecisionTreeRegressor"),
    "random_forest_regressor": ("from sklearn.ensemble import RandomForestRegressor", "RandomForestRegressor"),
    "gradient_boosting_regressor": ("from sklearn.ensemble import GradientBoostingRegressor", "GradientBoostingRegressor"),
    "adaboost_regressor": ("from sklearn.ensemble import AdaBoostRegressor", "AdaBoostRegressor"),
    "svr": ("from sklearn.svm import SVR", "SVR"),
    "knn_regressor": ("from sklearn.neighbors import KNeighborsRegressor", "KNeighborsRegressor"),
    "mlp_regressor": ("from sklearn.neural_network import MLPRegressor", "MLPRegressor"),
    "xgboost_regressor": ("from xgboost import XGBRegressor", "XGBRegressor"),
    "lightgbm_regressor": ("from lightgbm import LGBMRegressor", "LGBMRegressor"),
    "catboost_regressor": ("from catboost import CatBoostRegressor", "CatBoostRegressor"),
    # extend with remaining MODEL_CATALOG keys the same way if you want full coverage
}


def generate_model_code_snippet(
    *, model_key: str, target_column: str, best_params: Dict[str, Any],
    metrics: Dict[str, float], train_score: Optional[float],
    primary_metric: str, primary_score: Any, overfitting_detected: bool,
) -> str:
    """
    Standalone script reproducing THIS candidate's real train/test result.
    Every value here came out of the actual fitted pipeline — this is code
    generation off real state, not an LLM writing plausible-looking code.
    """
    import_line, class_name = MODEL_IMPORT_MAP.get(
        model_key, ("from sklearn.ensemble import RandomForestClassifier", "RandomForestClassifier")
    )
    params_str = ", ".join(f"{k}={v!r}" for k, v in (best_params or {}).items())
    uses_accuracy = "accuracy" in metrics

    lines = [
        "import pandas as pd",
        "from sklearn.model_selection import train_test_split",
        import_line,
        "from sklearn.metrics import accuracy_score" if uses_accuracy else "from sklearn.metrics import mean_squared_error",
        "",
        "# 1. Load your data",
        "df = pd.read_csv('your_dataset.csv')",
        f"X = df.drop(columns=['{target_column}'])",
        f"y = df['{target_column}']",
        "",
        "# 2. Same split this run used",
        f"X_train, X_test, y_train, y_test = train_test_split(X, y, test_size={TEST_SIZE}, random_state={RANDOM_STATE})",
        "",
        "# NOTE: preprocessing (encoding/scaling/imputation) this run applied before fitting",
        "# is omitted here for brevity — see the .joblib bundle for the exact fitted transformers.",
        "",
        "# 3. This run's winning hyperparameters",
        f"model = {class_name}({params_str})" if params_str else f"model = {class_name}()",
        "model.fit(X_train, y_train)",
        "",
        "# 4. Predict on both splits to check for overfitting",
        "train_preds = model.predict(X_train)",
        "test_preds = model.predict(X_test)",
        "",
    ]
    if uses_accuracy:
        lines += [
            "train_accuracy = accuracy_score(y_train, train_preds)",
            "test_accuracy = accuracy_score(y_test, test_preds)",
            "",
            'print(f"Training Accuracy: {train_accuracy * 100:.2f}%")',
            'print(f"Testing Accuracy:  {test_accuracy * 100:.2f}%")',
            'print(f"Performance Gap:   {(train_accuracy - test_accuracy) * 100:.2f}%")',
        ]
    else:
        lines += [
            "train_mse = mean_squared_error(y_train, train_preds)",
            "test_mse = mean_squared_error(y_test, test_preds)",
            "",
            'print(f"Training MSE: {train_mse:.4f}")',
            'print(f"Testing MSE:  {test_mse:.4f}")',
        ]
    if overfitting_detected:
        lines += [
            "",
            f"# This run's actual result: train {primary_metric}={train_score}, test {primary_metric}={primary_score}",
            "# — matches the overfitting flagged in the report.",
        ]
    return "\n".join(lines)

def candidate_sort_key(
    task: str, metrics: Dict[str, float], metrics_plan: Optional[List[str]] = None
) -> float:
    if task == "clustering" and not metrics.get("supports_prediction", True):
        return -1_000_000.0
    metric_name, metric_value = select_primary_metric(task, metrics, metrics_plan)
    direction = METRIC_OPTIMIZATION.get(metric_name, "max")
    key = metric_value if direction == "max" else -metric_value
    # Degenerate-predictor guard: a model that predicts one class for every row has balanced accuracy of exactly
    # 0.5, yet it scores recall = 1.0 (predict all-positive) or precision = 1.0, so a recall/precision goal could
    # crown it the winner. Demote it below every non-degenerate candidate (ordering among degenerate ones is kept).
    if task == "binary_classification":   # binary only: for k classes a constant predictor scores 1/k, not 0.5
        _bal = metrics.get("balanced_accuracy")
        if isinstance(_bal, (int, float)) and math.isfinite(_bal) and _bal <= 0.5 + 1e-9:
            key -= 10.0
    return key


def summarize_pipeline(preprocessing_plan: List[str], feature_plan: List[str], reduction_plan: List[str], best_model_name: str) -> str:
    parts = []
    if preprocessing_plan:
        parts.append("Preprocessing: " + ", ".join(preprocessing_plan))
    if feature_plan:
        parts.append("Feature engineering: " + ", ".join(feature_plan))
    if reduction_plan:
        parts.append("Dimensionality reduction: " + ", ".join(reduction_plan))
    parts.append(f"Selected model: {best_model_name}")
    return " | ".join(parts)

def ingest_data_node(state: AutoMLState) -> AutoMLState:
    _append_workflow(state, "ingest_data")

    cache_key = _ingest_cache_key(state["input_path"])
    cached = _INGEST_PROFILE_CACHE.get(cache_key)
    if cached is not None:
        state["dataframe"] = cached["dataframe"].copy()
        state["dataset_profile"] = dict(cached["dataset_profile"])
        state["original_profile"] = dict(cached["original_profile"])
        state["raw_schema"] = dict(cached["raw_schema"])
        state["sample_rows"] = list(cached["sample_rows"])
        state["_ingest_profile_cache_hit"] = True   # NEW
        return state

    df, delimiter_warning = read_tabular_file(state["input_path"])
    if delimiter_warning:
        _warn(state, delimiter_warning)
    df = df.copy()
    df.columns = make_unique_columns(df.columns)
    # STRONG placeholders are unambiguous "no value" markers -> always NaN.
    PLACEHOLDER_NULLS = {
        "?", "??", "n/a", "N/A", "na", "NA", "null", "NULL", "",
        "-", "--", "n.a.", "N.A.", "nil", "Nil", "NIL", "missing", "Missing", "MISSING",
        "#N/A", "#NA", "NAN", "N.A", "n.a",
    }
    # WEAK placeholders ("unknown", "none", ...) are often a REAL category in
    # categorical columns (e.g. bank-marketing poutcome="unknown" means "no
    # previous campaign", ~82% of rows). Blindly converting them to NaN and
    # mode-imputing overwrote that signal. They are converted to NaN only in
    # columns that are otherwise numeric (where the token can only mean "missing");
    # in genuinely categorical columns they are kept as their own level.
    WEAK_PLACEHOLDER_NULLS_LOWER = {
        "unknown", "none", "undefined", "not available", "not applicable",
    }
    obj_cols = df.select_dtypes(include="object").columns
    before_na = int(df[obj_cols].isin(PLACEHOLDER_NULLS).sum().sum()) if len(obj_cols) else 0
    if before_na:
        df[obj_cols] = df[obj_cols].replace(list(PLACEHOLDER_NULLS), np.nan)
        _warn(state, f"Converted {before_na} placeholder value(s) (e.g. '?') to missing across {len(obj_cols)} text column(s).")
    weak_converted: Dict[str, int] = {}
    weak_kept: Dict[str, int] = {}
    for _col in df.select_dtypes(include="object").columns:
        _ser = df[_col]
        _is_weak = _ser.astype(str).str.strip().str.lower().isin(WEAK_PLACEHOLDER_NULLS_LOWER) & _ser.notna()
        _n_weak = int(_is_weak.sum())
        if not _n_weak:
            continue
        _rest = _ser[~_is_weak].dropna()
        _rest_numeric = (not _rest.empty) and bool(pd.to_numeric(_rest, errors="coerce").notna().all())
        if _rest_numeric:
            df.loc[_is_weak, _col] = np.nan
            weak_converted[_col] = _n_weak
        else:
            weak_kept[_col] = _n_weak
    if weak_converted:
        _warn(state, f"Converted 'unknown'-style placeholders to missing in numeric-looking column(s): {weak_converted}.")
    if weak_kept:
        _warn(state, f"Kept 'unknown'/'none'-style values as a real category (not imputed) in categorical column(s): {weak_kept}.")

    _CURRENCY_OR_COMMA_RE = r"[,$€£]"

    def _clean_numeric_text(series: pd.Series) -> pd.Series:
        stripped = series.astype(str).str.strip()
        has_percent = stripped.str.endswith("%")
        cleaned = stripped.str.replace(_CURRENCY_OR_COMMA_RE, "", regex=True)
        cleaned = cleaned.str.replace("%", "", regex=False)
        parsed = pd.to_numeric(cleaned, errors="coerce")
        return parsed.where(~has_percent, parsed / 100.0)

    recheck_cols = df.select_dtypes(include="object").columns
    recovered = []
    recovered_formatted = []
    for col in recheck_cols:
        non_null = df[col].dropna()
        if non_null.empty:
            continue
        parsed = pd.to_numeric(non_null, errors="coerce")
        if parsed.notna().all():
            df[col] = pd.to_numeric(df[col], errors="coerce")
            recovered.append(col)
            continue
        cleaned_non_null = _clean_numeric_text(non_null)
        if cleaned_non_null.notna().all():
            df[col] = _clean_numeric_text(df[col].astype(str)).where(df[col].notna())
            recovered_formatted.append(col)
    if recovered:
        _warn(
            state,
            f"Recovered {len(recovered)} numeric column(s) that were stored as text due to "
            f"placeholder values: {recovered}.",
        )
    if recovered_formatted:
        _warn(
            state,
            f"Recovered {len(recovered_formatted)} numeric column(s) that were stored as "
            f"formatted text (currency symbols, thousands separators, or percent signs): "
            f"{recovered_formatted}.",
        )

    state["dataframe"] = df
    state["_ingest_cache_key"] = cache_key  # picked up by profile_data_node below
    return state


def validate_schema_node(state: AutoMLState) -> AutoMLState:
    _append_workflow(state, "validate_schema")
    df = state["dataframe"].copy()

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    all_null_columns = [col for col in df.columns if df[col].isna().all()]
    if all_null_columns:
        df = df.drop(columns=all_null_columns)
        _warn(state, f"Dropped all-null columns: {all_null_columns}")

    if df.shape[1] == 0:
        raise ValueError("All columns were empty after validation.")

    state["dataframe"] = df
    return state


def profile_data_node(state: AutoMLState) -> AutoMLState:
    _append_workflow(state, "profile_data")
    if state.pop("_ingest_profile_cache_hit", False):
        return state  # ingest_data_node already restored profile/schema/sample_rows from cache

    df = state["dataframe"]
    profile = profile_dataframe(df)
    state["dataset_profile"] = profile
    state["original_profile"] = {
        "row_count": profile["row_count"],
        "column_count": profile["column_count"],
        "missing_cells": profile["missing_cells"],
        "duplicate_rows": profile["duplicate_rows"],
    }
    state["raw_schema"] = profile["column_summaries"]
    state["sample_rows"] = df.head(8).replace({np.nan: None}).to_dict(orient="records")

    cache_key = state.pop("_ingest_cache_key", None)
    if cache_key is not None:
        _INGEST_PROFILE_CACHE[cache_key] = {
            "dataframe": state["dataframe"].copy(),
            "dataset_profile": dict(state["dataset_profile"]),
            "original_profile": dict(state["original_profile"]),
            "raw_schema": dict(state["raw_schema"]),
            "sample_rows": list(state["sample_rows"]),
        }
    return state

def infer_task_type_node(state: AutoMLState) -> AutoMLState:
    _append_workflow(state, "infer_task_type")
    decision = run_supervisor_decision(
        profile=state["dataset_profile"],
        schema=state["raw_schema"],
        sample_rows=state["sample_rows"],
        mode=state.get("mode", "auto"),
        manual_task=state.get("manual_task"),
        target_column_hint=state.get("target_column_hint"),
        time_column_hint=state.get("time_column_hint"),
        user_goal=state.get("user_goal", ""),
        decision_mode=state.get("decision_mode", "llm"),
        supervisor_model=state.get("supervisor_model_override"),
        random_seed=state.get("random_seed"),
    )
    state["supervisor_decision"] = decision
    state["selected_task"] = decision["final_selected_task"]
    state["v2_guards"] = "true" if _v2_guards_enabled() else "false"

    # Surface ablation/cost-accounting instrumentation at the top level of
    # state so callers (e.g. control_experiment.py) don't need to reach into
    # the nested decision dict.
    state["decision_mode_used"] = decision.get("decision_mode")
    state["supervisor_model_used"] = decision.get("supervisor_model")
    state["decision_confidence"] = decision.get("decision_confidence", 0)
    state["decision_confidence_reason"] = decision.get("decision_confidence_reason", "")
    state["supervisor_llm_latency_seconds"] = decision.get("supervisor_llm_latency_seconds")
    state["supervisor_llm_tokens_total"] = (decision.get("supervisor_llm_tokens") or {}).get("total_tokens")
    state["training_llm_latency_seconds"] = decision.get("training_llm_latency_seconds")
    state["training_llm_tokens_total"] = (decision.get("training_llm_tokens") or {}).get("total_tokens")

    # decision_mode="llm" silently falling back to the deterministic/random
    # decision (bad API key, wrong model id, malformed response, timeout,
    # etc.) used to be indistinguishable from an intentional deterministic
    # run — nothing recorded *why*. Surface it both as a warning and as a
    # dedicated top-level field so control_experiment.py can put it in a
    # column instead of losing it.
    supervisor_llm_error = decision.get("supervisor_llm_error")
    state["supervisor_llm_error"] = supervisor_llm_error
    if supervisor_llm_error and state.get("decision_mode", "llm") == "llm":
        _warn(
            state,
            f"Supervisor LLM call failed; used deterministic fallback instead. "
            f"Reason: {supervisor_llm_error}",
        )

    # Same treatment for the dedicated training-plan LLM — previously its
    # failures were invisible (see _run_training_plan_llm in supervisor.py).
    training_llm_error = decision.get("training_llm_error")
    state["training_llm_error"] = training_llm_error
    if training_llm_error and state.get("decision_mode", "llm") == "llm":
        _warn(
            state,
            f"Training-plan LLM call failed; kept the supervisor's/fallback's "
            f"training-related fields instead. Reason: {training_llm_error}",
        )
    return state


def _apply_target_task_hard_correction(state: AutoMLState) -> None:
    """
    Sanity-checks that the resolved target_column can actually support
    selected_task BEFORE preprocessing/training runs, instead of discovering
    ~30+ seconds into training that every row got dropped after numeric
    coercion (the "has no usable values for task 'regression'" failure).
    This is an objectively-broken combination, not a judgment call — a
    target that is <50% numeric-coercible can never fit a regression model,
    and a target with under 2 usable classes can never fit a classifier,
    regardless of any other decision made downstream. Same pattern as the
    sibling checks in _apply_hard_corrections(): auto-fix when a safe
    replacement exists, log it via _record_hard_correction so the report
    says plainly what changed and why; hard-error only when there is truly
    no usable column left.

    Most commonly triggered when resolve_target_column() falls back to
    TARGET_NAME_HINTS or "last column in the file" because nothing in
    target_column_hint / the supervisor's own pick matched an actual
    column — e.g. an earthquake CSV with no column literally named
    'target'/'label'/etc. resolves to 'country' (the last column) even
    though 'magnitude' is the intended numeric target.
    """
    task = state.get("selected_task")
    target = state.get("target_column")
    df = state.get("dataframe")
    if df is None or not target or target not in df.columns:
        return
    if not _task_has_supervision(task):
        return

    series = df[target]

    if _task_is_regression(task):
        numeric_ratio = float(pd.to_numeric(series, errors="coerce").notna().mean())
        if numeric_ratio >= 0.5:
            return  # usable as-is, nothing to correct

        candidates: List[Tuple[str, float]] = []
        for col in df.columns:
            if col == target:
                continue
            ratio = float(pd.to_numeric(df[col], errors="coerce").notna().mean())
            if ratio >= 0.5:
                candidates.append((col, ratio))

        if not candidates:
            _error(
                state,
                f"Target column '{target}' is only {numeric_ratio:.0%} numeric-coercible "
                f"and cannot support task '{task}', and no other column in the dataset is "
                f"numeric enough to use instead. Set target_column_hint explicitly to the "
                f"correct numeric column, or pick a non-regression task."
            )
            return

        ratio_by_col = dict(candidates)
        lower_map = {str(c).lower(): c for c, _ in candidates}
        hinted = next((lower_map[h] for h in TARGET_NAME_HINTS if h in lower_map), None)
        new_target = hinted or max(candidates, key=lambda item: item[1])[0]

        _record_hard_correction(
            state,
            field="target_column",
            was=target,
            now=new_target,
            reason=(
                f"'{target}' was only {numeric_ratio:.0%} numeric-coercible and cannot "
                f"support task '{task}'; repointed to '{new_target}', which is "
                f"{ratio_by_col[new_target]:.0%} numeric-coercible."
            ),
        )
        state["target_column"] = new_target

    elif _task_is_classification(task):
        non_null = series.dropna()
        n_classes = int(non_null.nunique())
        if len(non_null) == 0 or n_classes < 2:
            _error(
                state,
                f"Target column '{target}' has only {n_classes} usable class(es) after "
                f"dropping missing values, which cannot support task '{task}' (needs at "
                f"least 2). Set target_column_hint explicitly to the correct label column."
            )
        elif (
            _v2_guards_enabled()
            and state.get("mode") != "manual"
            and _target_is_clearly_continuous(df, target)
        ):
            new_task = "regression"
            n_unique = int(pd.to_numeric(non_null, errors="coerce").nunique())
            _record_hard_correction(
                state, field="selected_task", was=task, now=new_task,
                reason=(
                    f"target '{target}' is numeric with {n_unique} distinct values, so it cannot be a "
                    f"{task.replace('_', ' ')} label; switched to regression"
                ),
            )
            state["selected_task"] = new_task
            decision = state.get("supervisor_decision") or {}
            decision["final_selected_task"] = new_task
            decision["suggested_task"] = new_task
            decision["metrics"] = list(_DEFAULT_METRICS_BY_TASK[new_task])
            decision["imbalance_handling"] = "none"
            state["supervisor_decision"] = decision


def detect_target_node(state: AutoMLState) -> AutoMLState:
    _append_workflow(state, "detect_target")
    df = state["dataframe"]
    selected_task = state["selected_task"]
    supervisor = state.get("supervisor_decision", {})

    target_column, target_resolution_method = resolve_target_column(
        df,
        selected_task,
        state.get("target_column_hint"),
        supervisor.get("target_column"),
        supervisor.get("target_detection_method"),
    )
    state["target_column"] = target_column
    state["target_resolution_method"] = target_resolution_method
    hint = state.get("target_column_hint")
    _hint_usable = bool(hint and hint in df.columns)
    if _hint_usable and _task_has_supervision(selected_task):
        # Safety net: a hint is normally never touched, but if it is NOT a usable target
        # (e.g. high-cardinality text) AND the goal text names exactly one valid other column,
        # let arbitration take over. It is recorded as a hard correction, never silent.
        _named_ok = [c for c in goal_named_columns(state.get("user_goal", "") or "", df.columns)
                     if c != hint and not validate_target(df, c)]
        if validate_target(df, hint) and len(_named_ok) == 1:
            _hint_usable = False
    if _task_has_supervision(selected_task) and not _hint_usable:
        target_column, target_resolution_method = _arbitrate_target(
            state, df, selected_task, target_column, target_resolution_method
        )
        state["target_column"] = target_column
        state["target_resolution_method"] = target_resolution_method
        selected_task = state.get("selected_task", selected_task)
    if target_resolution_method == "last_column_guess":
        _warn(
            state,
            f"No target column was specified and none matched a common target name "
            f"(e.g. 'label', 'target', 'churn') — guessed '{target_column}' because it's the "
            f"last column. If this is wrong, re-run with the correct target column specified.",
        )
        _record_soft_flag(
            state,
            field="target_column",
            value=target_column,
            note=(
                "Target column was not specified or inferable from column names; the last "
                "column in the dataset was used as a best-effort guess. Verify this is "
                "actually the column you want to predict."
            ),
        )
    elif target_resolution_method == "supervisor_last_resort_guess":
        _warn(
            state,
            f"No target column was specified and none matched a common target name or the "
            f"stated goal — guessed '{target_column}' as the most label-like column "
            f"(this run's decision path did not go through a live LLM call, or the LLM call "
            f"failed). If this is wrong, re-run with the correct target column specified.",
        )
        _record_soft_flag(
            state,
            field="target_column",
            value=target_column,
            note=(
                "Target column was not specified, inferable from column names, or named in "
                "the goal text; it was inferred by scoring which column looks most like a "
                "label. Verify this is actually the column you want to predict."
            ),
        )
    state["time_column"] = resolve_time_column(
        df,
        state.get("time_column_hint"),
        supervisor.get("time_column"),
        state["raw_schema"],
    )

    if selected_task in UNSUPPORTED_ADVANCED_TASKS:
        _error(state, f"Task '{selected_task}' is scaffolded in the workflow but needs a dedicated implementation before training.")
    elif _task_has_supervision(selected_task) and not state.get("target_column"):
        _error(state, "A target column could not be resolved for the selected supervised task.")
    else:
        _apply_target_task_hard_correction(state)

    return state


def choose_preprocessing_node(state: AutoMLState) -> AutoMLState:
    _append_workflow(state, "choose_preprocessing")
    decision = state.get("supervisor_decision", {})
    if "auto_optimize" in state.get("user_goal", "").lower():
        plan = ["remove_duplicates", "impute_missing_median", "encode_categorical", "scale_numeric"]
    else:
        plan = decision.get("preprocessing", []) or ["impute_missing", "encode_categorical", "scale_numeric", "schema_alignment"]
    state["preprocessing_plan"] = list(dict.fromkeys(plan))

    # ── Fine-grained decisions from the supervisor (+ training-plan LLM) ─────
    state["missing_value_strategy"] = decision.get(
        "missing_value_strategy", {"numeric": "median", "categorical": "most_frequent"}
    )
    state["duplicate_handling"] = decision.get("duplicate_handling", "drop_duplicates")
    state["outlier_strategy"] = decision.get("outlier_strategy", "clip_iqr")
    state["encoding_type"] = decision.get("encoding_type", "onehot")
    state["scaling_method"] = decision.get("scaling_method", "standard")
    state["normalization"] = bool(decision.get("normalization", False))
    state["imbalance_handling"] = decision.get("imbalance_handling", "none")
    state["feature_interactions"] = bool(decision.get("feature_interactions", False))
    state["polynomial_features"] = decision.get("polynomial_features", {"enabled": False, "degree": 2})
    state["feature_selection_plan"] = decision.get("feature_selection", {"enabled": False, "method": "none", "k": 20})
    state["cross_validation_strategy"] = decision.get("cross_validation_strategy", "train_test_split")
    state["cv_folds"] = int(decision.get("cv_folds", 5) or 5)
    try:
        dropped = detect_id_like_columns(state["dataframe"], state.get("target_column"), state.get("raw_schema", {}))
    except Exception:
        dropped = []
    if _task_has_supervision(state.get("selected_task", "")) and state.get("target_column"):
        try:
            leaky = leakage_columns_to_drop(state["dataframe"], state.get("target_column"))
        except Exception:
            leaky = {}
        _all_feats = [c for c in state["dataframe"].columns if c != state.get("target_column")]
        _leak_new = {c: r for c, r in leaky.items() if c not in dropped}
        if _all_feats and not [c for c in _all_feats if c not in dropped and c not in _leak_new]:
            # Dropping the flagged columns would leave nothing to train on (e.g. a dataset with a
            # single, strongly predictive feature). Keep them and say so instead of failing the run.
            _warn(
                state,
                f"Leakage guard skipped: it flagged {sorted(_leak_new)} but removing them would leave no "
                f"features. They were kept; treat the reported metrics as possibly inflated. Reasons: {_leak_new}",
            )
            _leak_new = {}
        for leak_col, leak_reason in _leak_new.items():
            dropped.append(leak_col)
            _record_hard_correction(
                state, field="dropped_features", was=f"{leak_col} kept",
                now=f"{leak_col} dropped", reason=f"leakage guard: {leak_reason}",
            )
    state["dropped_features"] = dropped
    if dropped:
        _warn(state, f"Dropped ID-like column(s) before training (not used as features): {dropped}")
    # ── Deterministic decision trace — rule-based, not LLM-narrated ────────
    profile = state.get("dataset_profile", {}) or {}
    column_summaries = profile.get("column_summaries", {}) or {}
    target = state.get("target_column")
    numeric_cols = [c for c in profile.get("numeric_columns", []) if c != target]
    categorical_cols = [
        c for c, s in column_summaries.items()
        if s.get("semantic_type") in {"categorical", "bool"} and c != target
    ]
    row_count = int(profile.get("row_count", 1) or 1)
    col_count = int(profile.get("column_count", 1) or 1)
    missing_pct = float(profile.get("missing_cells", 0) or 0) / max(1, row_count * col_count) * 100

    _trace(state, "Feature scan",
           f"Detected {len(numeric_cols)} numerical feature(s) and {len(categorical_cols)} categorical feature(s).")

    if not categorical_cols:
        _trace(state, "Encoding", "No categorical features present — encoding skipped.",
               rule="IF categorical_features == 0 THEN skip encoding")
    else:
        _trace(state, "Encoding",
               f"{len(categorical_cols)} categorical feature(s) found — applying {state['encoding_type']} encoding.",
               rule="IF categorical_features > 0 THEN apply encoding_type")

    if missing_pct == 0:
        _trace(state, "Missing values", "0% missing values detected — imputation skipped.",
               rule="IF missing_percentage == 0 THEN skip imputation")
    else:
        strat = state["missing_value_strategy"]
        _trace(state, "Missing values",
               f"{missing_pct:.1f}% missing cells — imputing numeric with {strat.get('numeric')}, categorical with {strat.get('categorical')}; "
               f"columns >= {MISSING_FLAG_THRESHOLD:.0%} missing get a missing-indicator (numeric) or a 'missing' category "
               f"(categorical), and columns >= {MISSING_DROP_THRESHOLD:.0%} missing are dropped.",
               rule="IF missing_percentage > 0 THEN impute using missing_value_strategy")

    if state["imbalance_handling"] != "none":
        _trace(state, "Class imbalance",
               f"Imbalance handling applied: {state['imbalance_handling']}.",
               rule="IF class imbalance detected THEN apply imbalance_handling (oversampling, not SMOTE)")

    _apply_soft_flags_preprocessing(state)
    _reconcile_dataset_studio_operations(state)
    return state


def preprocessing_strategy_from_state(state: AutoMLState) -> Dict[str, Any]:
    """Bundles the state's granular decisions into the dict build_preprocessor expects."""
    return {
        "missing_value_strategy": state.get("missing_value_strategy") or {"numeric": "median", "categorical": "most_frequent"},
        "outlier_strategy": state.get("outlier_strategy", "clip_iqr"),
        "encoding_type": state.get("encoding_type", "onehot"),
        "scaling_method": state.get("scaling_method", "standard"),
        "normalization": bool(state.get("normalization", False)),
    }


# Tree-based estimators split on raw feature thresholds, so scaling/
# normalization is mathematically a no-op for them — it changes no split
# points and no predictions. Used to build a dynamic (per-model) pipeline
# instead of applying the shared scaling step to every candidate uniformly,
# so the "Robust Scaling" decision actually only touches the models that
# benefit from it (linear/kernel/neural), not Random Forest or Gradient
# Boosting just because they happened to train in the same run.
SCALE_INSENSITIVE_MODEL_NAMES = {
    "decision_tree", "decision_tree_regressor",
    "random_forest", "random_forest_regressor",
    "gradient_boosting", "gradient_boosting_regressor",
    "adaboost", "adaboost_regressor",
    "xgboost", "xgboost_regressor",
    "lightgbm", "lightgbm_regressor",
    "catboost", "catboost_regressor",
    "ovr_random_forest",
}

# The coarse model_families this codebase supports (see MODEL_CATALOG in
# model_recommender.py) that are NOT scale-insensitive — i.e. every family
# other than tree_models. linear_models (regularized linear/logistic
# regression), kernel_models (SVM, KNN — literally distance/kernel based),
# and neural_models (MLP, gradient-descent trained) all mathematically
# depend on comparable feature scales to fit or predict correctly. This is
# not a style preference; it mirrors the same scale-sensitivity distinction
# SCALE_INSENSITIVE_MODEL_NAMES above already encodes at the model-name
# level, just phrased at the family level for the hard-correction check in
# _apply_hard_corrections().
SCALE_SENSITIVE_FAMILIES = {"linear_models", "kernel_models", "neural_models"}

# scikit-learn's KFold/StratifiedKFold/TimeSeriesSplit all raise ValueError
# below this — there's no valid interpretation of "1-fold cross-validation".
MIN_CV_FOLDS = 2

# Minimum meaningful polynomial degree when polynomial_features is enabled —
# degree 0 or 1 doesn't add any interaction/polynomial terms, so "enabled"
# with degree < 2 is a contradiction, not a style choice.
MIN_POLYNOMIAL_DEGREE = 2


def _record_hard_correction(state: AutoMLState, *, field: str, was: Any, now: Any, reason: str) -> None:
    """
    Logs an auto-fix of an objectively-broken decision/config combination —
    NOT a judgment call. See _apply_hard_corrections() below for what
    qualifies. Every entry says exactly what changed and why, so the report
    can state it as fact rather than silently overriding the prior value.
    """
    state.setdefault("hard_corrections", []).append(
        {"field": field, "was": was, "now": now, "reason": reason}
    )
    _warn(state, f"[Auto-corrected] {field}: {was!r} -> {now!r} — {reason}")


def _record_soft_flag(state: AutoMLState, *, field: str, value: Any, note: str) -> None:
    """
    Logs an advisory note about a genuine judgment-call decision (mean vs.
    median, keeping duplicates, skipping outlier handling, etc.) WITHOUT
    changing it — the decision made it into training exactly as chosen. See
    _apply_soft_flags() below.
    """
    state.setdefault("soft_flags", []).append(
        {"field": field, "value": value, "note": note}
    )


def _apply_hard_corrections(state: AutoMLState) -> None:
    """
    Auto-fixes decision/config combinations that are verifiably broken —
    not "might hurt results," but mathematically or mechanically wrong —
    and logs each fix via _record_hard_correction(). Called once
    model_families is known (end of choose_model_family_node), since the
    scaling check needs both scaling_method and model_families.

    Deliberately narrow: only combinations where there's no reasonable
    reading of the decision that makes sense are corrected here. Anything
    that's a defensible judgment call belongs in _apply_soft_flags()
    instead, which only flags, never changes.
    """
    families = set(state.get("model_families") or [])
    if state.get("scaling_method") == "none" and families & SCALE_SENSITIVE_FAMILIES:
        sensitive_hit = sorted(families & SCALE_SENSITIVE_FAMILIES)
        _record_hard_correction(
            state,
            field="scaling_method",
            was="none",
            now="standard",
            reason=(
                f"model_families includes {', '.join(sensitive_hit)}, which train on distance, "
                "kernel, or gradient-descent math that requires comparably-scaled features to fit "
                "or predict correctly — this isn't a style choice the way, say, standard vs. robust "
                "scaling is. Tree-based families are unaffected and continue to train unscaled."
            ),
        )
        state["scaling_method"] = "standard"

    strategy = state.get("cross_validation_strategy", "train_test_split")
    folds = int(state.get("cv_folds", 5) or 0)
    if strategy in {"kfold", "stratified_kfold", "time_series_split"} and folds < MIN_CV_FOLDS:
        _record_hard_correction(
            state,
            field="cv_folds",
            was=folds,
            now=MIN_CV_FOLDS,
            reason=(
                f"{strategy} requires at least {MIN_CV_FOLDS} folds — scikit-learn raises an error "
                f"below that, it isn't a smaller-but-valid cross-validation."
            ),
        )
        state["cv_folds"] = MIN_CV_FOLDS
        folds = MIN_CV_FOLDS

    # Small-dataset guard: StratifiedKFold requires every class to have at
    # least `n_splits` members (sklearn raises "n_splits=N cannot be greater
    # than the number of members in each class" otherwise). The supervisor
    # LLM picks cv_folds from general reasoning (it defaults to 5 — see the
    # control-experiment CSVs), with no visibility into how small the
    # rarest class actually is. On a <500-row "small" dataset this is a
    # real, common combination (e.g. 60 rows, a 45/15 class split, folds=5
    # means the minority class averages only 3 rows per fold). The
    # transparency cross_val_score pass elsewhere already swallows this via
    # try/except, but the *reported* cv_folds/cv_strategy would still
    # overstate what actually ran (or silently produce cv_mean_score=None
    # with no explanation). Clamp here, once, so state["cv_folds"] always
    # reflects a value that will actually work, and the correction shows up
    # in the report like any other hard correction.
    if strategy == "stratified_kfold" and state.get("target_column"):
        try:
            target_col = state["target_column"]
            df_ref = state.get("dataframe")
            if df_ref is not None and target_col in df_ref.columns:
                class_counts = df_ref[target_col].value_counts()
                min_class_count = int(class_counts.min()) if len(class_counts) else 0
                if 0 < min_class_count < folds:
                    if min_class_count < MIN_CV_FOLDS:
                        # Not enough members in the rarest class for ANY valid
                        # stratified split — fall back to plain (unstratified)
                        # k-fold, which doesn't require per-class minimums.
                        _record_hard_correction(
                            state,
                            field="cross_validation_strategy",
                            was="stratified_kfold",
                            now="kfold",
                            reason=(
                                f"the rarest class in the target has only {min_class_count} row(s), "
                                f"too few for stratified_kfold to split at all (needs >= {MIN_CV_FOLDS} "
                                "per class) — falling back to plain k-fold instead."
                            ),
                        )
                        state["cross_validation_strategy"] = "kfold"
                    else:
                        _record_hard_correction(
                            state,
                            field="cv_folds",
                            was=folds,
                            now=min_class_count,
                            reason=(
                                f"stratified_kfold with {folds} folds needs at least {folds} rows in "
                                f"every class, but the rarest class only has {min_class_count} — "
                                f"scikit-learn would raise an error. Reduced to {min_class_count} folds, "
                                "the largest value every class can support."
                            ),
                        )
                        state["cv_folds"] = min_class_count
        except Exception:
            # Never let this guard itself break the run — worst case, the
            # existing try/except around the transparency CV pass still
            # protects training from crashing.
            pass

    poly = state.get("polynomial_features") or {}
    if poly.get("enabled") and int(poly.get("degree", 0) or 0) < MIN_POLYNOMIAL_DEGREE:
        was_degree = poly.get("degree")
        _record_hard_correction(
            state,
            field="polynomial_features.degree",
            was=was_degree,
            now=MIN_POLYNOMIAL_DEGREE,
            reason=(
                f"polynomial_features was enabled with degree={was_degree!r}, which produces no "
                "polynomial or interaction terms at all — degree must be >= 2 for 'enabled' to mean "
                "anything."
            ),
        )
        state["polynomial_features"] = {**poly, "degree": MIN_POLYNOMIAL_DEGREE}


def _apply_soft_flags_preprocessing(state: AutoMLState) -> None:
    """
    Flags (never changes) genuine preprocessing judgment calls, using
    signals already computed in dataset_profile. Called at the end of
    choose_preprocessing_node, before duplicates_found is known — the
    duplicate-specific flag is added separately in preprocess_data_node
    once that number exists.
    """
    profile = state.get("dataset_profile", {}) or {}
    skewness = profile.get("skewness", {}) or {}
    missing_cfg = state.get("missing_value_strategy") or {}
    if missing_cfg.get("numeric") == "mean":
        skewed_cols = [c for c, s in skewness.items() if isinstance(s, (int, float)) and abs(s) > 1.0]
        if skewed_cols:
            _record_soft_flag(
                state,
                field="missing_value_strategy.numeric",
                value="mean",
                note=(
                    f"Mean imputation is sensitive to skew/outliers, and {len(skewed_cols)} numeric "
                    f"column(s) ({', '.join(skewed_cols[:5])}{'…' if len(skewed_cols) > 5 else ''}) are "
                    "notably skewed (|skew| > 1). Median imputation would be more robust here, but mean "
                    "was kept as decided."
                ),
            )

    if state.get("outlier_strategy") in (None, "none"):
        extreme_skew_cols = [c for c, s in skewness.items() if isinstance(s, (int, float)) and abs(s) > 2.0]
        if extreme_skew_cols:
            _record_soft_flag(
                state,
                field="outlier_strategy",
                value=state.get("outlier_strategy") or "none",
                note=(
                    f"No outlier handling was applied, but {len(extreme_skew_cols)} numeric column(s) "
                    f"({', '.join(extreme_skew_cols[:5])}{'…' if len(extreme_skew_cols) > 5 else ''}) show "
                    "heavy skew (|skew| > 2), which is often a symptom of extreme outliers. This may be "
                    "the right call if those values are legitimate, not noise — outlier handling was left "
                    "off as decided."
                ),
            )

    target = state.get("target_column")
    task = state.get("selected_task")
    if (
        state.get("imbalance_handling") in (None, "none")
        and task in {"binary_classification", "multiclass_classification"}
        and target
        and target in state.get("dataframe", pd.DataFrame()).columns
    ):
        try:
            counts = state["dataframe"][target].value_counts()
        except Exception:
            counts = None
        if counts is not None and len(counts) >= 2 and counts.max() > 0:
            ratio = counts.min() / counts.max()
            if ratio < 0.2:
                _record_soft_flag(
                    state,
                    field="imbalance_handling",
                    value="none",
                    note=(
                        f"The target classes are imbalanced (smallest class is {ratio * 100:.1f}% the size "
                        "of the largest) but no imbalance handling was applied. This can bias a model "
                        "toward the majority class — kept as decided in case that reflects the real-world "
                        "class distribution you want the model to learn."
                    ),
                )


# ── Goal-alignment review (educational only — never corrective) ─────────────
# Distinct from both _apply_hard_corrections (auto-fixes objectively broken
# configs) and _apply_soft_flags_preprocessing (the model's own judgment
# calls, flagged for the user's awareness). This one instead compares what
# the USER explicitly asked for (user_preprocessing_overrides) against what
# the supervisor independently decided for that same field, and — if they
# differ — notes whether the supervisor's choice is the one the stated
# user_goal would actually favor. It never changes a decision field; the
# supervisor already decided independently of any user override before this
# function runs. See goal_alignment_notes in state.py.
#
# Maps a preprocessing field -> {goal keyword: preferred value}. Used ONLY to
# generate the educational note below. Extend as you add goal keywords/fields.
_GOAL_PREFERENCE_HINTS: Dict[str, Dict[str, str]] = {
    "missing_value_strategy.numeric": {"accuracy": "median", "recall": "median"},
    "scaling_method": {"accuracy": "standard", "simplicity": "none"},
    "imbalance_handling": {"recall": "oversample", "simplicity": "none"},
    "outlier_strategy": {"accuracy": "clip", "simplicity": "none"},
}


def _apply_goal_alignment_review(state: AutoMLState) -> None:
    """
    Purely educational — never corrective. Compares what the user manually
    picked (state["user_preprocessing_overrides"]) against what the
    supervisor independently decided for the same field (already final in
    state at this point in the graph), and notes whether that choice serves
    the stated user_goal. Call this AFTER _apply_hard_corrections() and
    _apply_soft_flags_preprocessing(), so the model_chose values being
    compared are final — and before pipeline_explanation is built, since
    that's where goal_alignment_notes gets rendered.

    This never mutates any decision field, only appends to
    goal_alignment_notes. Silently returns if the user didn't supply any
    manual overrides (the common case), so this is a no-op unless the
    frontend actually collected manual preprocessing picks.
    """
    overrides = state.get("user_preprocessing_overrides") or {}
    if not overrides:
        return

    goal = (state.get("user_goal") or "").lower()

    for field, user_value in overrides.items():
        if "." in field:
            base, sub = field.split(".", 1)
            model_value = (state.get(base) or {}).get(sub)
        else:
            model_value = state.get(field)

        aligned = str(user_value).strip().lower() == str(model_value).strip().lower()

        note = None
        for goal_keyword, preferred in _GOAL_PREFERENCE_HINTS.get(field, {}).items():
            if goal_keyword in goal and not aligned and str(preferred).lower() == str(model_value).lower():
                note = (
                    f"You selected {user_value!r} for {field}. Given your stated goal of "
                    f"prioritizing {goal_keyword}, {preferred!r} is generally the stronger "
                    f"choice — that's what this run used instead."
                )
                break

        if note is None:
            note = (
                "Matches what the supervisor independently chose for this run."
                if aligned else
                f"You selected {user_value!r}; the supervisor used {model_value!r} instead, "
                "based on the dataset and your stated goal."
            )

        state.setdefault("goal_alignment_notes", []).append({
            "field": field,
            "user_chose": user_value,
            "model_chose": model_value,
            "aligned": aligned,
            "note": note,
        })


_DATASET_STUDIO_IMPUTE_OPS = {
    "impute_mean", "impute_median", "impute_mode", "impute_constant",
    "fill_forward", "fill_backward", "drop_nulls",
}
_DATASET_STUDIO_OUTLIER_OPS = {"clip_outliers"}
_DATASET_STUDIO_SCALE_OPS = {"normalize"}
_DATASET_STUDIO_VALUE_TOUCHING_OPS = (
    _DATASET_STUDIO_IMPUTE_OPS | _DATASET_STUDIO_OUTLIER_OPS | _DATASET_STUDIO_SCALE_OPS
)


def _resolve_studio_column_renames(operations: List[Dict[str, Any]]):
    """
    Dataset Studio ops reference columns by whatever name they had AT THE
    TIME of that op — a rename later in the same session means an earlier
    op's `col` no longer matches the final saved file's columns. Returns a
    resolver function mapping any name seen in `operations` to its final
    name after all rename_column ops are applied, so later checks (target/
    dropped_features/scaling_method, which only know final names) line up.
    """
    rename_map: Dict[str, str] = {}
    for op_item in operations or []:
        if (op_item.get("op") or "").strip().lower() == "rename_column":
            old, new = op_item.get("col"), op_item.get("new_name")
            if old and new:
                rename_map[old] = new

    def _final(name: str) -> str:
        seen = set()
        while name in rename_map and name not in seen:
            seen.add(name)
            name = rename_map[name]
        return name

    return _final


def _record_dataset_studio_flag(state: AutoMLState, *, kind: str, op: str, col: str, note: str) -> None:
    state.setdefault("dataset_studio_reconciliation", []).append(
        {"kind": kind, "op": op, "col": col, "note": note}
    )


def _reconcile_dataset_studio_operations(state: AutoMLState) -> None:
    """
    Dataset Studio (/api/edit-dataset) operations are applied to the raw
    file BEFORE this pipeline ever profiles the data, and are already
    irreversibly baked into state["dataframe"] by the time we get here —
    unlike _apply_hard_corrections (which fixes a broken in-memory
    decision), there is nothing to correct here, only facts to report.
    Called at the end of choose_preprocessing_node, once target_column,
    dropped_features, and scaling_method are all known.

    Three kinds of flag, matching the hard/soft split used elsewhere:
      - dead_effect  (factual): the edited column turned out to be the
        target or got dropped as ID-like, so the edit never reached the
        model as a feature.
      - redundancy   (factual): the user's own normalize op and the
        pipeline's independent scaling_method both touch the same column.
      - goal_relevance (judgment call, never changed): the user dropped a
        column before task/target were known, which may or may not have
        been the right call.
    """
    operations = state.get("dataset_studio_operations") or []
    if not operations:
        return

    final_name = _resolve_studio_column_renames(operations)
    target = state.get("target_column")
    dropped = set(state.get("dropped_features") or [])
    scaling_method = state.get("scaling_method")
    task = state.get("selected_task") or "the selected task"

    for op_item in operations:
        op = (op_item.get("op") or "").strip().lower()
        col = op_item.get("col")
        if not op or not col:
            continue
        col = final_name(col)

        if target and col == target and op in _DATASET_STUDIO_VALUE_TOUCHING_OPS:
            _record_dataset_studio_flag(
                state, kind="dead_effect", op=op, col=col,
                note=(
                    f"You applied '{op}' to '{col}' in Dataset Studio, but '{col}' ended up being "
                    "the target column for this run — that operation had no effect on the model, "
                    "since target columns aren't preprocessed as features."
                ),
            )
            continue

        if col in dropped and op in _DATASET_STUDIO_VALUE_TOUCHING_OPS:
            _record_dataset_studio_flag(
                state, kind="dead_effect", op=op, col=col,
                note=(
                    f"You applied '{op}' to '{col}' in Dataset Studio, but '{col}' was dropped as an "
                    "ID-like column before training — that operation had no effect on the model."
                ),
            )
            continue

        if op == "normalize" and scaling_method and scaling_method != "none":
            method = op_item.get("method", "minmax")
            _record_dataset_studio_flag(
                state, kind="redundancy", op=op, col=col,
                note=(
                    f"You {method}-normalized '{col}' in Dataset Studio; the pipeline's own "
                    f"scaling_method={scaling_method} will scale it again on top of that. Usually "
                    "harmless — scaling already-scaled data rarely changes much — but worth knowing "
                    "if results look off."
                ),
            )

        if op == "drop_column":
            _record_dataset_studio_flag(
                state, kind="goal_relevance", op=op, col=col,
                note=(
                    f"You dropped '{col}' in Dataset Studio before this run's task or target were "
                    f"known. Columns like this are sometimes predictive for {task} — if results are "
                    "weaker than expected, consider keeping it in a future run."
                ),
            )


# Models whose own .fit() already performs an internal CV loop, so the
# "transparency" cross_val_score pass in _train_supervised_candidates would
# nest an outer CV around an inner one — cost multiplies (outer_folds x
# inner_folds fits) for marginal extra signal. svc_rbf's calibrated
# probability=True does 5-fold Platt scaling per fit; mlp's iterative solver
# makes repeated full refits similarly expensive relative to the value of
# one more CV estimate.
TRANSPARENCY_CV_SKIP_MODEL_NAMES = {"svc_rbf", "mlp"}


def _default_cv_repeats(n_rows: Optional[int]) -> int:
    """More repeats where data is small (noisy folds), fewer as data grows."""
    if not n_rows:
        return 1
    if n_rows <= 1000:
        return 5
    if n_rows <= 5000:
        return 3
    return 1


def build_cv_splitter(state: AutoMLState, task: str, n_rows: Optional[int] = None):
    """Builds the cross-validation splitter object the supervisor asked for.

    KFold / StratifiedKFold are upgraded to their Repeated* versions on small
    datasets (state["cv_repeats"] overrides). A fixed random_state means every
    candidate is scored on IDENTICAL folds, which is what makes the paired
    comparison in paired_cv_comparison() valid."""
    strategy = state.get("cross_validation_strategy", "train_test_split")
    folds = int(state.get("cv_folds", 5) or 5)
    repeats = int(state.get("cv_repeats") or _default_cv_repeats(n_rows))
    state["cv_repeats"] = repeats
    if strategy == "stratified_kfold" and task in {"binary_classification", "multiclass_classification"}:
        if repeats > 1:
            return RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=RANDOM_STATE)
        return StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    if strategy == "kfold":
        if repeats > 1:
            return RepeatedKFold(n_splits=folds, n_repeats=repeats, random_state=RANDOM_STATE)
        return KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    if strategy == "time_series_split":
        state["cv_repeats"] = 1
        return TimeSeriesSplit(n_splits=folds)
    return None  # signals "use a plain train_test_split, no extra CV pass"


def paired_cv_comparison(candidates, best_name: str, cv_folds: int, alpha: float = 0.05) -> Optional[Dict[str, Any]]:
    """Paired, variance-corrected comparison of the chosen model vs every other
    candidate on identical repeated-CV fold scores.

    Uses the Nadeau-Bengio corrected resampled t-test: fold scores from
    repeated CV share training data, so the naive paired t-test is far too
    liberal. Variance is inflated by (1/k + n_test/n_train), with
    n_test/n_train = 1/(cv_folds-1). p-values get Holm correction across the
    comparisons. "Tied" means the chosen model was NOT significantly different
    from that candidate — the report should say "statistically tied", not
    "wins", in that case."""
    scores = {c["name"]: np.asarray(c["cv_fold_scores"], dtype=float)
              for c in candidates if c.get("cv_fold_scores")}
    if best_name not in scores or len(scores) < 2:
        return None
    ref = scores[best_name]
    k = len(ref)
    if k < 4 or cv_folds < 2:
        return None
    correction = 1.0 / k + 1.0 / (cv_folds - 1)
    rows = []
    for name, sc in scores.items():
        if name == best_name or len(sc) != k:
            continue
        d = ref - sc
        var = float(np.var(d, ddof=1))
        mean_d = float(np.mean(d))
        if var <= 1e-18:
            p = 1.0 if abs(mean_d) < 1e-12 else 0.0
        else:
            t_stat = mean_d / float(np.sqrt(correction * var))
            p = float(2 * _student_t.sf(abs(t_stat), df=k - 1))
        rows.append({"model": name, "mean_cv_score_diff": round(mean_d, 6), "p_value": p})
    if not rows:
        return None
    # Holm step-down adjustment
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p_value"])
    running = 0.0
    m = len(rows)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * rows[i]["p_value"]))
        rows[i]["p_value_holm"] = round(running, 6)
        rows[i]["p_value"] = round(rows[i]["p_value"], 6)
        rows[i]["significantly_different"] = running < alpha
    tied = [r["model"] for r in rows if not r["significantly_different"]]
    return {
        "method": "Nadeau-Bengio corrected resampled t-test on identical repeated-CV folds, Holm-adjusted",
        "reference_model": best_name,
        "alpha": alpha,
        "n_fold_scores": k,
        "comparisons": sorted(rows, key=lambda r: r["p_value"]),
        "statistically_tied_with_best": tied,
        "best_is_significantly_better_than_all": not tied and all(r["mean_cv_score_diff"] > 0 for r in rows),
    }


def maybe_oversample(
    X: pd.DataFrame, y: pd.Series, imbalance_handling: str, state: Optional[AutoMLState] = None
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Simple random oversampling of minority classes when the supervisor decided
    'oversample'. Kept dependency-free (no imblearn) via sklearn's resample.

    When `state` is given, the outcome is recorded in state["oversample_applied"] and
    state["oversample_skip_reason"] so the report can say what really happened. A failure
    is logged as a warning instead of being swallowed. With AUTOML_V2_GUARDS on, it also
    refuses to oversample when the label has too many classes (a continuous target mistaken
    for classes) or the result would be too large to hold in memory.
    """
    if imbalance_handling != "oversample":
        return X, y

    def _note(applied: bool, reason: Optional[str] = None) -> None:
        if state is not None:
            state["oversample_applied"] = applied
            state["oversample_skip_reason"] = reason
            if not applied and reason and not reason.startswith("classes already balanced"):
                _warn(state, f"Oversampling was requested but not applied: {reason}")

    try:
        y_series = pd.Series(y).reset_index(drop=True)
        X_df = pd.DataFrame(X).reset_index(drop=True)
        counts = y_series.value_counts()
        if counts.empty or counts.max() == counts.min():
            _note(False, "classes already balanced")
            return X, y
        majority_n = int(counts.max())
        if _v2_guards_enabled():
            n_classes = int(len(counts))
            est_bytes = majority_n * n_classes * max(int(X_df.shape[1]), 1) * 8
            if n_classes > OVERSAMPLE_MAX_CLASSES:
                _note(False, f"{n_classes} classes exceeds the cap of {OVERSAMPLE_MAX_CLASSES}")
                return X, y
            if est_bytes > OVERSAMPLE_MAX_BYTES:
                _note(False, f"oversampled set would need about {est_bytes / 1024 ** 3:.1f} GiB "
                             f"({majority_n * n_classes} rows x {X_df.shape[1]} columns)")
                return X, y
        frames_X = [X_df]
        frames_y = [y_series]
        for label, n in counts.items():
            if n >= majority_n:
                continue
            mask = y_series == label
            X_minor = X_df[mask]
            y_minor = y_series[mask]
            X_up, y_up = resample(
                X_minor, y_minor,
                replace=True,
                n_samples=majority_n - int(n),
                random_state=RANDOM_STATE,
            )
            frames_X.append(X_up)
            frames_y.append(y_up)
        X_out = pd.concat(frames_X, axis=0).reset_index(drop=True)
        y_out = pd.concat(frames_y, axis=0).reset_index(drop=True)
        _note(True, None)
        return X_out, y_out
    except Exception as exc:
        _note(False, f"error: {type(exc).__name__}: {exc}")
        return X, y


# ── Duplicate-row diagnostics + leakage-safe splitting ──────────────────────
# Exact duplicate rows in a small, low-cardinality feature space (e.g. a
# handful of 1-10 ordinal columns) are almost never data-entry errors — many
# genuinely different records collapse onto the same feature pattern purely
# by chance (a common real-world "textbook normal" profile, for example).
# Blindly running df.drop_duplicates() before training destroys that signal
# and can skew the class balance hard if the duplicated pattern concentrates
# in one class. The actual problem duplicates cause is train/test leakage —
# an identical row appearing on both sides lets the model "recognize" it
# during evaluation instead of generalizing, inflating every metric — and
# group_aware_train_test_split() below solves that directly, by keeping
# every occurrence of a given feature pattern entirely on one side of the
# split, so rows no longer need to be deleted just to avoid leakage.

def analyze_duplicate_rows(df: pd.DataFrame, target_column: Optional[str] = None) -> Dict[str, Any]:
    """
    Ground-truth diagnostics about duplicate rows, computed directly from
    the dataframe (independent of any decision the supervisor LLM makes or
    any report text). Returns:
      n_rows, n_duplicate_rows_involved, n_rows_dropped_if_deduped,
      pct_dropped_if_deduped, n_unique_duplicate_patterns,
      class_distribution_overall_pct / class_distribution_in_duplicates_pct
      (only if target_column given), and likely_legitimate — a heuristic
      True when the duplicated rows collapse into far fewer unique patterns
      than rows involved, i.e. plausibly repeated real presentations rather
      than accidental exact copies of otherwise-unique records.
    """
    dup_mask = df.duplicated(keep=False)
    n_involved = int(dup_mask.sum())
    n_dropped = int(df.duplicated(keep="first").sum())
    unique_patterns = int(df[dup_mask].drop_duplicates().shape[0]) if n_involved else 0

    result: Dict[str, Any] = {
        "n_rows": len(df),
        "n_duplicate_rows_involved": n_involved,
        "n_rows_dropped_if_deduped": n_dropped,
        "pct_dropped_if_deduped": round(n_dropped / max(1, len(df)) * 100, 1),
        "n_unique_duplicate_patterns": unique_patterns,
        "likely_legitimate": bool(n_involved and unique_patterns and unique_patterns <= n_involved / 2),
    }

    if target_column and target_column in df.columns and n_involved:
        result["class_distribution_overall_pct"] = {
            str(k): round(v * 100, 1) for k, v in df[target_column].value_counts(normalize=True).items()
        }
        result["class_distribution_in_duplicates_pct"] = {
            str(k): round(v * 100, 1)
            for k, v in df.loc[dup_mask, target_column].value_counts(normalize=True).items()
        }

    return result


def _row_group_ids(feature_df: pd.DataFrame) -> np.ndarray:
    """Deterministic group id per row, based on FEATURE values only (never
    the target). Two rows share a group id iff every feature column
    matches exactly — that's the definition of "would leak if split apart."
    """
    if feature_df.shape[1] == 0:
        # pd.util.hash_pandas_object(index=False) on a 0-column frame returns
        # a 0-length array regardless of row count, which crashes the Series
        # construction a few lines up the stack with a length-mismatch error
        # instead of explaining what actually went wrong. A genuinely
        # feature-less dataframe means every column got resolved as either
        # the target or a dropped_feature — almost always a target/schema
        # detection bug (e.g. read_tabular_file() falling back to a single
        # mis-delimited column) rather than something the run can proceed
        # from, so fail with a clear, actionable message here instead.
        raise ValueError(
            f"No feature columns remain after removing the target column and "
            f"dropped_features — {feature_df.shape[0]} rows but 0 usable "
            "columns. This usually means the dataset was parsed with the "
            "wrong delimiter (check for a single mega-column) or the target "
            "column was resolved incorrectly."
        )
    return pd.util.hash_pandas_object(feature_df, index=False).values


def group_aware_train_test_split(
    feature_df: pd.DataFrame,
    y: pd.Series,
    test_size: float,
    random_state: int,
    stratify: bool = True,
):
    """
    Drop-in replacement for sklearn's train_test_split(X, y, test_size,
    random_state, stratify=...) that guarantees identical feature rows
    (duplicates) land entirely in train or entirely in test — never split
    across both — while keeping every row (no deletion).

    When stratify=True, tries StratifiedGroupKFold first so class balance
    is preserved as well as group integrity; falls back to a plain
    GroupShuffleSplit (group integrity only) if that's unavailable. Falls
    back to a regular (non-grouped) train_test_split only if there are
    fewer than 2 distinct groups — i.e. there's nothing to group.
    """
    groups = _row_group_ids(feature_df)
    n_groups = len(np.unique(groups))

    if n_groups < 2:
        return train_test_split(
            feature_df, y, test_size=test_size, random_state=random_state,
            stratify=y if stratify else None,
        )

    train_idx = test_idx = None

    if stratify and _HAS_STRATIFIED_GROUP_KFOLD:
        try:
            n_splits = max(2, round(1 / test_size))
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            train_idx, test_idx = next(sgkf.split(feature_df, y, groups))
        except Exception:
            train_idx = test_idx = None

    if train_idx is None:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(gss.split(feature_df, y, groups))

    X_train = feature_df.iloc[train_idx].reset_index(drop=True)
    X_test = feature_df.iloc[test_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)
    return X_train, X_test, y_train, y_test


def preprocess_data_node(state: AutoMLState) -> AutoMLState:
    _append_workflow(state, "preprocess_data")
    df = state["dataframe"]
    # Ground truth, computed once regardless of strategy, so the report can
    # always quote a real number instead of just echoing "drop_duplicates".
    dup_diagnostics = analyze_duplicate_rows(df, target_column=state.get("target_column"))
    state["duplicates_found"] = int(df.duplicated().sum())
    state["duplicates_removed"] = 0
    # Kept for the report / decision_trace — see analyze_duplicate_rows()
    # docstring for field meanings (unique patterns, per-class split, etc.).
    state["duplicate_diagnostics"] = dup_diagnostics

    if state.get("duplicate_handling", "drop_duplicates") == "drop_duplicates":
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        removed = before - len(df)
        if removed > 0:
            state["dataframe"] = df
            _warn(state, f"Dropped {removed} duplicate row(s) per supervisor decision.")
        state["duplicates_removed"] = removed
    elif state["duplicates_found"] > 0:
        # Genuine judgment call — duplicates might be legitimate repeat
        # observations (e.g. repeated real-world patterns in a small,
        # low-cardinality feature space) rather than data-entry errors, so
        # this is only ever flagged, never auto-dropped. Train/test leakage
        # from these rows is handled separately and unconditionally by
        # group_aware_train_test_split() at training time, so keeping them
        # here no longer trades data loss for leakage risk — it's just data
        # retained safely.
        dup_pct = state["duplicates_found"] / max(1, len(df)) * 100
        if dup_pct >= 1.0:
            n_patterns = dup_diagnostics.get("n_unique_duplicate_patterns", 0)
            legitimacy_note = (
                f" These {state['duplicates_found']} rows collapse into only {n_patterns} distinct "
                "pattern(s), consistent with genuinely repeated real-world presentations rather than "
                "copy-paste errors." if dup_diagnostics.get("likely_legitimate") else ""
            )
            _record_soft_flag(
                state,
                field="duplicate_handling",
                value="keep",
                note=(
                    f"{state['duplicates_found']} duplicate row(s) ({dup_pct:.1f}% of the dataset) were "
                    "found and intentionally kept, to avoid discarding real data and skewing the class "
                    "balance." + legitimacy_note + " Train/test leakage from these rows is prevented at "
                    "split time (see group_aware_train_test_split), not by deleting them."
                ),
            )
    return state


def choose_feature_engineering_node(state: AutoMLState) -> AutoMLState:
    _append_workflow(state, "choose_feature_engineering")
    plan = state.get("supervisor_decision", {}).get("feature_engineering", []) or ["variance_filter"]
    state["feature_engineering_plan"] = list(dict.fromkeys(plan))
    return state


def apply_feature_engineering_node(state: AutoMLState) -> AutoMLState:
    _append_workflow(state, "apply_feature_engineering")
    return state


def choose_dimensionality_reduction_node(state: AutoMLState) -> AutoMLState:
    _append_workflow(state, "choose_dimensionality_reduction")
    plan = state.get("supervisor_decision", {}).get("dimensionality_reduction", [])
    state["dimensionality_reduction_plan"] = list(dict.fromkeys(plan))
    return state


def apply_dimensionality_reduction_node(state: AutoMLState) -> AutoMLState:
    _append_workflow(state, "apply_dimensionality_reduction")
    return state


_GOAL_TASK_MISMATCH_RE = re.compile(
    r"\b(recall|precision|f1|false[- ]negatives?|false[- ]positives?|sensitivity|specificity)\b", re.IGNORECASE)
_NON_CLASSIFICATION_TASKS = {"regression", "multioutput_regression", "time_series_forecasting"}


def _goal_task_mismatch_note(user_goal: str, task: Optional[str]) -> Optional[str]:
    """Goal asks for a classification metric but the task is regression-like. Returned as a
    note so the run reports a handled goal/task mismatch instead of silently reinterpreting it."""
    if task in _NON_CLASSIFICATION_TASKS and _GOAL_TASK_MISMATCH_RE.search(user_goal or ""):
        return (f"Goal/task mismatch: the goal names a classification metric (recall/precision/F1) but the "
                f"task is {task}, where it is undefined. Goal ignored for model ranking; ranking by the "
                f"task's regression metric instead.")
    return None


def _apply_goal_scope(candidates: List[Dict[str, Any]], user_goal: str):
    """Goal-conditioned scoping of the Auto-mode candidate pool and tuning (returns
    (candidates, notes, disable_tuning)). AUTOML_GOAL_SCOPING=off restores the full pool, so a
    scoped arm and a full-pool arm can be run and compared.
      simplicity goal    -> only interpretability rank <= 1 (linear models, decision tree)
      training-cost goal -> drop kernel/neural families and turn hyperparameter tuning off"""
    if os.getenv("AUTOML_GOAL_SCOPING", "on").strip().lower() in {"off", "0", "false", "no"}:
        return candidates, [], False
    from graph.model_recommender import (
        goal_requests_simplicity, _INTERPRETABILITY_RANK, _TRAINING_COST_GOAL_KEYWORDS,
    )
    goal = user_goal or ""
    notes: List[str] = []
    disable_tuning = False
    if goal_requests_simplicity(goal):
        kept = [r for r in candidates if _INTERPRETABILITY_RANK.get(r["model"], 3) <= 1]
        if kept:
            candidates = kept
            notes.append("Goal scoping: simplicity goal -> candidate pool limited to linear models and "
                         "decision trees (" + ", ".join(r["model"] for r in kept) + ").")
    if any(k in goal.lower() for k in _TRAINING_COST_GOAL_KEYWORDS):
        kept = [r for r in candidates if r.get("family") not in {"kernel_models", "neural_models"}]
        if kept:
            candidates = kept
        disable_tuning = True
        notes.append("Goal scoping: training-cost goal -> kernel/neural families dropped, "
                     "hyperparameter tuning disabled.")
    return candidates, notes, disable_tuning


def choose_model_family_node(state: AutoMLState) -> AutoMLState:
    _append_workflow(state, "choose_model_family")
    state["model_families"] = state.get("supervisor_decision", {}).get("model_families", [])
    state["metrics_plan"] = state.get("supervisor_decision", {}).get("metrics", [])
    metric_override_note = state.get("supervisor_decision", {}).get("metric_override_note")
    if metric_override_note:
        state.setdefault("goal_alignment_notes", []).append(metric_override_note)
    _mismatch = _goal_task_mismatch_note(state.get("user_goal") or "", state.get("selected_task"))
    if _mismatch:
        state["goal_task_mismatch"] = _mismatch
        state.setdefault("goal_alignment_notes", []).append(_mismatch)
    try:
        from graph.model_recommender import explain_metrics_plan
        state["metrics_rationale"] = explain_metrics_plan(
            task=state["selected_task"],
            metrics_plan=state["metrics_plan"],
            df=state["dataframe"],
            target_column=state.get("target_column"),
        )
    except Exception as exc:
        _warn(state, f"Could not generate metrics rationale: {exc}")
        state["metrics_rationale"] = ""
    # Auto mode only, and only for tasks the deterministic recommender covers
    # (binary/multiclass classification, regression). Prunes down to the
    # TOP_K_AUTO_CANDIDATE_MODELS best-scoring models GLOBALLY across every
    # wanted family — not top-3 *per family*, which could still add up to
    # 9+ candidates once the supervisor picked 3+ families (exactly what
    # spread this run's fixed tuning budget too thin to finish tuning
    # anything — see compute_tuning_budget_seconds()). Fewer candidates
    # sharing the same total budget means each one gets a real shot at
    # actually finishing its search instead of timing out and falling back
    # to defaults. score_models_for_dataset() already returns models sorted
    # by (recommended, confidence) globally, so this is just "take the
    # first K after filtering to wanted families" — no per-family bucketing.
    task = state.get("selected_task")
    if (
        state.get("mode") == "auto"
        and not state.get("selected_models")
        and task in {"binary_classification", "multiclass_classification", "regression"}
    ):
        from graph.model_recommender import score_models_for_dataset

        scored = score_models_for_dataset(
            task=task,
            profile=state.get("dataset_profile", {}),
            target_column=state.get("target_column"),
        )

        wanted_families = set(state["model_families"])
        candidates = [
            row for row in scored
            if not wanted_families or row["family"] in wanted_families
        ]
        candidates, _scope_notes, _scope_no_tuning = _apply_goal_scope(candidates, state.get("user_goal") or "")
        if _scope_notes:
            state.setdefault("goal_alignment_notes", []).extend(_scope_notes)
        if _scope_no_tuning:
            state["enable_hyperparameter_tuning"] = False
        pruned_models = [row["model"] for row in candidates[:TOP_K_AUTO_CANDIDATE_MODELS]]
        # add:
        # _score_model() never sees user_goal, so a goal like "prioritize
        # interpretability" can still lose logistic_regression/decision_tree
        # to XGBoost purely on confidence — leaving _goal_tradeoff_note()
        # with no genuinely interpretable model to recommend later. Force
        # the single most interpretable candidate actually available into
        # the pruned set when that's the stated goal.
        from graph.model_recommender import goal_requests_simplicity, _INTERPRETABILITY_RANK
        if goal_requests_simplicity(state.get("user_goal") or "") and candidates:
            most_interpretable = min(candidates, key=lambda r: _INTERPRETABILITY_RANK.get(r["model"], 3))
            if most_interpretable["model"] not in pruned_models:
                pruned_models = pruned_models[:-1] + [most_interpretable["model"]]
        if pruned_models:
            state["selected_models"] = pruned_models
            _emit_progress(
                state, 0.34,
                f"Pre-filtered to the top {len(pruned_models)} recommended candidate "
                f"model(s) across every family the supervisor picked, so each one gets "
                f"a real hyperparameter-tuning budget instead of splitting it too thin…",
                "log-step",
            )
    profile = state.get("dataset_profile", {}) or {}
    row_count = int(profile.get("row_count", 0) or 0)
    size_label = "small" if row_count < 500 else ("medium-sized" if row_count < 20000 else "large")
    family_label = ", ".join(f.replace("_", " ") for f in state["model_families"]) or "all families"
    _trace(state, "Model family selection",
           f"Selected {family_label} — {size_label} dataset ({row_count} rows). "
           f"Individual algorithms within each family are chosen and trained deterministically below, not by the LLM.",
           rule="Coarse family = supervisor decision; algorithm-level choice = fixed candidate set in build_candidate_estimators()")

    # Hard corrections need both scaling_method (chosen in
    # choose_preprocessing_node) and model_families (just set above), so
    # this is the earliest point both are known — before any pipeline gets
    # built downstream.
    _apply_hard_corrections(state)
    return state

#  Hyperparameter tuning 
#
# Budget-aware RandomizedSearchCV layered on top of the existing fixed-param
# candidates in build_candidate_estimators(). Search spaces are modest by
# design — this is a bounded random search, not an exhaustive grid — and the
# number of trials/folds automatically scales down as the dataset or the
# candidate count grows. Callers can also disable it entirely via
# state["enable_hyperparameter_tuning"] = False for the old fixed-param
# behaviour.
#
# IMPORTANT — fairness fix: this budget used to be one shared deadline
# consumed first-come-first-served across candidates in the order they
# happen to appear in build_candidate_estimators(). That meant whichever
# models were defined earlier in the dict always got tuned, and later ones
# (often knn/catboost/mlp) silently fell back to fixed defaults once the
# clock ran out — a leaderboard "winner" picked between a tuned model and
# several untuned ones isn't a fair comparison, and this got *worse* as
# datasets grew, since slower per-model fits burned the shared clock faster.
# The budget below is now split into a guaranteed minimum slice per model
# (TUNING_MIN_PER_MODEL_SECONDS) with unused time banked forward for later
# candidates, so tuning fairness no longer depends on dict ordering.

TUNING_WALLCLOCK_BUDGET_SECONDS = 240  # base total budget for small/medium datasets
# Raised from 120 -> 240 after fixing the n_jobs nesting bug above: with
# fits no longer fighting each other for cores, actual fit times dropped
# well under this budget, but every candidate was STILL falling back to
# untuned defaults because the tuning budget itself (not CPU contention)
# was the bottleneck — 120s split 3 ways left ~40s/candidate, not enough
# for a HalvingRandomSearchCV pass over n_estimators up to 500. There's
# headroom for this under TUNING_WALLCLOCK_BUDGET_MAX_SECONDS below.
# Hard ceiling on total tuning wall-clock time even for very large datasets —
# the total budget below scales up with dataset size, but never past this.
TUNING_WALLCLOCK_BUDGET_MAX_SECONDS = 480
# Every candidate gets at least this much of its own tuning time, regardless
# of how much earlier candidates used. This is what actually fixes the
# insertion-order bias — no model can be starved to zero just because of
# where it sits in the loop.
TUNING_MIN_PER_MODEL_SECONDS = 8

# Hard ceiling on any ONE trial inside _fit_search_with_checkpointing, separate
# from the model's overall tuning_deadline. Without this, thread.join(timeout=...)
# is bounded by "whatever's left of the model's whole tuning slice" — which can
# be minutes — so a single pathological hyperparameter draw can legitimately
# occupy the entire remaining slice before the checkpointing logic ever gets a
# chance to declare it abandoned. That let one hung trial blow past the
# outer per-cell hard subprocess timeout (control_experiment.py) before this
# function's own graceful-degrade path ever fired, losing every earlier
# checkpointed trial along with it. 60s is generously above what any normal
# trial on TUNING_SEARCH_MAX_ROWS-capped data should take; a trial that
# exceeds it is far more likely stuck than merely slow.
TUNING_MAX_TRIAL_SECONDS = 60

# sklearn scoring-string equivalent of each PRIMARY_METRIC_BY_TASK entry, so
# the tuning search in _fit_search_with_checkpointing can optimize the SAME
# metric the leaderboard ultimately ranks/reports on. Previously
# cross_val_score() there was called with no scoring= at all, which silently
# falls back to each estimator's default .score() — accuracy for classifiers,
# R^2 for regressors — regardless of what PRIMARY_METRIC_BY_TASK actually
# says for the task. On an imbalanced classification task (primary metric
# f1/f1_macro/f1_micro) that means tuning was picking hyperparameters that
# maximize accuracy, which a majority-class-leaning model can do while
# scoring poorly on the metric actually reported/ranked on — the tuning
# search's "best score so far" and the candidate's final reported metric
# were silently answering two different questions. None entries fall back to
# each estimator's default scorer, same as the old (accidental) behaviour.
PRIMARY_METRIC_TO_SKLEARN_SCORING: Dict[str, Optional[str]] = {
    "accuracy": "accuracy",
    "f1": "f1",
    "f1_macro": "f1_macro",
    "f1_micro": "f1_micro",
    # PATCH: without these, a recall/precision goal put "recall" first in
    # metrics_plan (see _reorder_metrics_for_goal in supervisor.py) so candidates
    # were RANKED on recall, but _sklearn_scoring_for_task skipped it (not in this
    # dict) and TUNED on the next metric instead. Binary numeric {0,1} targets use
    # these strings directly; string-labelled binary and >2-class targets go
    # through the make_scorer branch below.
    "recall": "recall",
    "precision": "precision",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
    "mape": "neg_mean_absolute_percentage_error",
    # No direct sklearn scoring string for these — leave the estimator's
    # default scorer in place rather than guess.
    "silhouette_score": None,
    "explained_variance": "explained_variance",
    "lift": None,
    "score": None,
}


# Binary-only scoring strings whose sklearn default (average="binary",
# pos_label=1) assumes the positive class is literally the integer/string
# "1". Any dataset with non-numeric or non-{0,1} class labels (e.g. 'B'/'M',
# '2'/'4', True/False-as-strings) makes sklearn raise "pos_label=1 is not a
# valid label" the moment the tuning search's cross_val_score tries to
# score a fold — see the make_scorer branch in _sklearn_scoring_for_task
# below, which builds an explicit pos_label instead of relying on the
# string scorer's built-in default. f1_macro/f1_micro/accuracy are exempt:
# accuracy has no pos_label concept, and macro/micro averaging looks at
# every class equally rather than assuming a single "positive" one.
_BINARY_POS_LABEL_SENSITIVE_METRICS = {
    "f1": f1_score,
    "precision": precision_score,
    "recall": recall_score,
}


def _sklearn_scoring_for_task(
    task: str,
    metrics_plan: Optional[List[str]] = None,
    y: Optional[Any] = None,
) -> Optional[Any]:
    """Returns the sklearn scoring= value matching this run's actual primary
    metric — either the plain sklearn scoring string, or (for binary f1/
    precision/recall against non-{0,1} class labels) a make_scorer bound to
    the dataset's actual positive label. Returns None to fall back to the
    estimator's default scorer when there's no direct equivalent.

    metrics_plan (goal-ordered — see select_primary_metric) takes priority
    over the static PRIMARY_METRIC_BY_TASK default, same as select_primary_metric
    itself. Without this, tuning could optimize hyperparameters for one metric
    (e.g. f1_macro) while the leaderboard ranks/reports a different one the
    stated goal actually asked for (e.g. recall) — the two would silently be
    answering different questions, same failure mode PRIMARY_METRIC_TO_SKLEARN_SCORING
    was originally added to fix for the accuracy-vs-primary-metric case.

    `y` (the training target for this candidate, when available) is what
    lets binary f1/precision/recall work at all on string-labeled targets
    (e.g. this codebase's breast-cancer 'B'/'M' target) — see
    _BINARY_POS_LABEL_SENSITIVE_METRICS above. Same convention as the
    pos_label already used at final-evaluation time in
    build_candidate_eval_data(): the alphabetically/numerically "greater"
    label is treated as positive. Callers that don't have y handy yet fall
    back to the plain scoring string, which still works for numeric {0,1}
    targets — only non-numeric-labeled binary targets need this branch.
    """
    metric_name = None
    _is_clf = task in {"binary_classification", "multiclass_classification"}
    for candidate_metric in (metrics_plan or []):
        if candidate_metric in PRIMARY_METRIC_TO_SKLEARN_SCORING:
            # PATCH: precision/recall/f1 are meaningless for non-classification tasks.
            if candidate_metric in _BINARY_POS_LABEL_SENSITIVE_METRICS and not _is_clf:
                continue
            metric_name = candidate_metric
            break
    if metric_name is None:
        metric_name = PRIMARY_METRIC_BY_TASK.get(task)

    if metric_name in _BINARY_POS_LABEL_SENSITIVE_METRICS and y is not None:
        try:
            unique_labels = sorted(pd.unique(pd.Series(y).dropna()).tolist())
        except Exception:
            unique_labels = []
        metric_func = _BINARY_POS_LABEL_SENSITIVE_METRICS[metric_name]
        if (
            task == "binary_classification"
            and len(unique_labels) == 2
            and unique_labels != [0, 1]
            and unique_labels != [False, True]
        ):
            pos_label = unique_labels[-1]
            return make_scorer(metric_func, pos_label=pos_label, zero_division=0)
        if len(unique_labels) > 2:
            # metrics_plan/task mismatch: a binary-only metric name (e.g. "f1")
            # survived into metrics_plan for a task that's actually multiclass
            # (>2 distinct y values) — sklearn's average="binary", pos_label=1
            # default would raise "pos_label=1 is not a valid label" the moment
            # cross_val_score tries to score a fold against string/high-
            # cardinality labels (e.g. this dataset's 49-country target). Macro-
            # average instead of crashing — the same averaging PRIMARY_METRIC_BY_TASK
            # already uses for multiclass tasks under f1_macro.
            # PATCH (root cause of "pos_label=1 is not a valid label: It should be
            # one of ['green' 'orange' 'red' 'yellow']" on every CV fold):
            # make_scorer(recall_score, average="macro") still hands sklearn a
            # default pos_label=1 when it fetches predictions, which raises for
            # string class labels even though macro-averaging never uses it.
            # sklearn's built-in "<metric>_macro" scorer strings set pos_label
            # correctly, so use those instead.
            return f"{metric_name}_macro"

    return PRIMARY_METRIC_TO_SKLEARN_SCORING.get(metric_name)
TUNING_MIN_ROWS = 30  # below this, CV folds are unreliable — skip tuning
# How many candidate models Auto mode trains at all, in total, once a task
# is one score_models_for_dataset() covers (see choose_model_family_node).
# This is the main lever for "does tuning actually finish": the total
# tuning budget from compute_tuning_budget_seconds() is fixed regardless of
# candidate count, so fewer candidates directly means more seconds — and
# more n_iter, since tuning_plan() only trims trial count above 6 models —
# per candidate. 3 was chosen so every candidate still gets a genuine
# search instead of a token one; raise it if you'd rather see more
# candidates at the cost of shallower tuning on each.
TOP_K_AUTO_CANDIDATE_MODELS = 3
# Above this many training rows, RandomizedSearchCV's own internal search
# (across tuning_cv folds x tuning_n_iter candidates) is run against a
# bounded, stratified subsample instead of the full training set — search
# cost was scaling directly with dataset size, which is the main reason
# large-dataset runs got slow. The winning hyperparameters are always
# refit on the FULL training set afterward (see the tuning block below),
# so the deployed/evaluated model never sees only the subsample — just the
# search that finds its hyperparameters does.
TUNING_SEARCH_MAX_ROWS = 20_000

# ── Feature-complexity scaling ────────────────────────────────────────────
# compute_tuning_budget_seconds()/tuning_plan() used to scale ONLY with row
# count. That's wrong: per-fit cost also grows with the number of feature
# columns (more one-hot/ordinal expansion, more text vectorization work),
# and this was confirmed in practice — CatBoost, XGBoost, and RandomForest
# ALL hit the tuning-timeout fallback on the same run against an
# 18-feature, mixed numeric/categorical/text dataset. Row count alone said
# this dataset should tune fine; it didn't, because every fit inside the
# search was paying an encoding/vectorization cost the budget never
# accounted for. TUNING_FEATURE_BASELINE is "how many features is
# 'typical'" — above it, the total budget scales up and the trial/fold
# count scales down; at or below it, behaviour is unchanged from before
# this fix.
TUNING_FEATURE_BASELINE = 15
# Text columns are disproportionately expensive per fit (vectorization,
# plus usually much higher output dimensionality than one categorical
# column encodes to), so they get their own multiplier on top of the raw
# feature count instead of being counted as "just another column".
TUNING_TEXT_COLUMN_COMPLEXITY_MULTIPLIER = 1.5


def _tuning_complexity_factor(n_features: int, n_text_features: int = 0) -> float:
    """>=1.0 multiplier reflecting how expensive a single fit is likely to
    be, driven by feature count (and text columns specifically). Used to
    scale UP the total tuning time budget and scale DOWN trial/fold counts.
    Returns 1.0 (no change from prior behaviour) for datasets at or below
    TUNING_FEATURE_BASELINE columns with no text features."""
    if n_features <= 0:
        return 1.0
    base_factor = max(1.0, n_features / TUNING_FEATURE_BASELINE)
    text_bonus = 1.0 + (
        max(0, n_text_features)
        * (TUNING_TEXT_COLUMN_COMPLEXITY_MULTIPLIER - 1.0)
        / TUNING_FEATURE_BASELINE
    )
    return base_factor * text_bonus

# Absolute ceiling on any single PLAIN fit (i.e. not the tuning search
# itself — the fixed-hyperparameter fit that runs after tuning succeeds,
# times out, or is skipped). Before this constant existed, only the tuning
# *search* was time-boxed; the fit that follows it had no timeout at all,
# so a candidate whose plain .fit() turned out to be pathologically slow
# (or was starved of CPU by an earlier abandoned tuning thread — see
# _fit_search_with_timeout's docstring) could hang the entire run past
# TUNING_WALLCLOCK_BUDGET_MAX_SECONDS with nothing to stop it. This is
# exactly what happened to the mlp_regressor candidate that took the whole
# run down: its tuning search timed out as designed, but the fallback
# plain fit that ran next had no bound and just kept going.
FIT_TIMEOUT_ABSOLUTE_MAX_SECONDS = 180
# Even if the run's hard deadline has already passed by the time a
# candidate reaches its plain fit, give it at least this much time rather
# than a doomed near-zero timeout — a candidate should get one real shot
# before being rejected, at the cost of a small, bounded overrun of the
# overall budget (bounded by FIT_TIMEOUT_ABSOLUTE_MAX_SECONDS above).
FALLBACK_FIT_MIN_SECONDS = 20

# Some model families are structurally heavier to fit than others at the
# SAME row/feature count — not because of any one dataset, but because of
# how the algorithm itself works (e.g. CatBoost's own categorical handling,
# MLP's gradient-descent training, kernel SVM's O(n^2)-ish behaviour). Giving
# every family an identical fallback-fit timeout systematically starves the
# heavier ones regardless of which dataset is running — a family that's
# 1.5-2x slower than a random forest on one dataset will be roughly that
# much slower on the next one too. This multiplier widens ONLY the fallback
# fit's timeout for known-heavier families; it never changes what data is
# fit on or how tuning trials are scored, and it's a per-MODEL-FAMILY
# constant, not tuned to any specific dataset in this codebase.
MODEL_FALLBACK_TIMEOUT_MULTIPLIER: Dict[str, float] = {
    "catboost": 1.8,
    "catboost_regressor": 1.8,
    "mlp": 1.4,
    "mlp_regressor": 1.4,
    "svc_rbf": 1.4,
    "svr": 1.4,
}


def _fallback_fit_timeout_seconds(model_name: str, run_hard_deadline: float) -> float:
    """Timeout for a candidate's plain (non-tuned or post-tuning-refit) fit.
    Centralizes the `min(FIT_TIMEOUT_ABSOLUTE_MAX_SECONDS, max(remaining,
    FALLBACK_FIT_MIN_SECONDS))` expression that used to be duplicated at
    every fallback call site in _train_supervised_candidates, and folds in
    MODEL_FALLBACK_TIMEOUT_MULTIPLIER so heavier model families
    consistently get a fairer shot across every dataset, not just the one
    that happened to expose the problem."""
    multiplier = MODEL_FALLBACK_TIMEOUT_MULTIPLIER.get(model_name, 1.0)
    remaining = max(run_hard_deadline - time.time(), FALLBACK_FIT_MIN_SECONDS)
    return min(FIT_TIMEOUT_ABSOLUTE_MAX_SECONDS * multiplier, remaining * multiplier)


def _fit_with_timeout(fit_callable: Any, timeout_seconds: float) -> None:
    """Generic version of _fit_search_with_timeout for a plain fit_callable
    (e.g. `lambda: pipeline.fit(X_train, y_train)`) instead of a search
    object. Same threading/can't-truly-kill-a-thread caveat applies — see
    that function's docstring for the full explanation. Raises TimeoutError
    if fit_callable hasn't finished within timeout_seconds; re-raises
    whatever exception fit_callable itself raised otherwise.
    """
    outcome: Dict[str, Any] = {}

    def _target() -> None:
        try:
            fit_callable()
        except Exception as exc:  # noqa: BLE001 — handed back to the caller's thread, not raised here
            outcome["error"] = exc
        else:
            outcome["done"] = True

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    thread.join(timeout=max(timeout_seconds, 0.1))
    if thread.is_alive():
        raise TimeoutError(
            f"fit() exceeded its {timeout_seconds:.1f}s budget and was abandoned for this candidate."
        )
    if "error" in outcome:
        raise outcome["error"]


def _fit_search_with_timeout(search: Any, X: Any, y: Any, timeout_seconds: float) -> None:
    """NOTE: no longer called anywhere in this file — the HalvingRandomSearchCV
    call site that used this was replaced by _fit_search_with_checkpointing(),
    which can't lose already-completed trials to a timeout the way this
    all-or-nothing wrapper does. Left in place (not deleted) in case some
    other call site still wants the simple "just abandon the whole search"
    behaviour deliberately.

    Runs search.fit(X, y) but gives up after timeout_seconds instead of
    blocking indefinitely. This is the safety net for exactly the kind of
    blowup that hit this run: tuning_deadline used to only be checked
    *before* calling search.fit(), so a fit that turned out to be far
    slower than expected (a mis-parsed date column, a threading/BLAS
    deadlock, a pathological hyperparameter draw, or anything else nobody
    anticipated) had nothing stopping it once started, and the whole run
    hung until an external timeout killed the process.

    Python threads can't be forcibly killed, so a timed-out fit isn't
    truly stopped — its daemon thread keeps running in the background
    (using CPU) until it finishes on its own or the process exits. What
    this DOES guarantee is that the training run itself stops waiting and
    moves on: the caller gets a TimeoutError, catches it exactly like any
    other tuning failure, and falls back to the fixed-hyperparameter
    pipeline for this candidate instead of stalling every other model
    behind it.
    """
    outcome: Dict[str, Any] = {}

    def _target() -> None:
        try:
            search.fit(X, y)
        except Exception as exc:  # noqa: BLE001 — handed back to the caller's thread, not raised here
            outcome["error"] = exc
        else:
            outcome["done"] = True

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    thread.join(timeout=max(timeout_seconds, 0.1))
    if thread.is_alive():
        raise TimeoutError(
            f"search.fit() exceeded its {timeout_seconds:.1f}s tuning budget and was abandoned; "
            "falling back to fixed hyperparameters for this candidate. (The abandoned fit keeps "
            "running in a background thread until it finishes or the process exits — Python "
            "can't forcibly kill a thread mid-computation — but it no longer blocks the rest of "
            "this training run.)"
        )
    if "error" in outcome:
        raise outcome["error"]


def _oversampled_fold_splits(cv: Any, X: Any, y: Any, random_state: int) -> list:
    """CV splits whose TRAIN indices are randomly oversampled per fold; validation indices stay untouched.

    Oversampling before CV puts copies of the same minority row in both the training and the validation
    fold, which inflates the tuning score. Because random oversampling is just "repeat some training rows",
    it can be expressed as repeated indices in each fold's train split: cross_val_score indexes X/y with them,
    so the model sees the balanced fold while the validation fold remains real, unduplicated data.
    Same rule as maybe_oversample(): every minority class is topped up to the majority-class count."""
    y_arr = np.asarray(y)
    rng = np.random.RandomState(random_state)
    splits = []
    for train_idx, test_idx in check_cv(cv, y, classifier=True).split(X, y):
        train_idx = np.asarray(train_idx)
        labels, counts = np.unique(y_arr[train_idx], return_counts=True)
        majority_n = int(counts.max()) if len(counts) else 0
        extra = []
        for label, n in zip(labels, counts):
            if n >= majority_n:
                continue
            pool = train_idx[y_arr[train_idx] == label]
            extra.append(rng.choice(pool, size=majority_n - int(n), replace=True))
        if extra:
            train_idx = np.concatenate([train_idx] + extra)
        splits.append((train_idx, np.asarray(test_idx)))
    return splits


def _fit_search_with_checkpointing(
    pipeline_builder: Any,
    param_distribution: Dict[str, Any],
    X: Any,
    y: Any,
    cv: Any,
    n_iter: int,
    deadline: float,
    random_state: int,
    n_jobs: int,
    on_trial_done: Optional[Any] = None,
    scoring: Optional[str] = None,
    oversample_train_folds: bool = False,
) -> Dict[str, Any]:
    """Trial-by-trial replacement for HalvingRandomSearchCV, so that a
    tuning run that runs out of time keeps the best hyperparameters found
    SO FAR instead of losing every completed trial.

    scoring: sklearn scoring string passed straight into cross_val_score().
    None falls back to each estimator's default .score() (accuracy for
    classifiers, R^2 for regressors) — pass the task's actual primary
    metric (see _sklearn_scoring_for_task) so "best score so far" here
    means the same thing as the metric the leaderboard ranks candidates
    on; otherwise tuning can happily maximize a metric nobody asked for.

    Each individual trial is bounded by min(remaining_budget,
    TUNING_MAX_TRIAL_SECONDS), not just remaining_budget — see
    TUNING_MAX_TRIAL_SECONDS's definition for why an unbounded per-trial
    timeout defeats the whole point of checkpointing between trials.

    The problem this fixes: HalvingRandomSearchCV.fit() (like every
    sklearn *SearchCV) only populates best_params_/best_estimator_ once the
    ENTIRE search finishes. _fit_search_with_timeout wraps that whole
    .fit() call in one thread.join(timeout=...) — so if trial 7 of 9 turns
    out to be pathologically slow (an unlucky hyperparameter draw, a
    convergence stall, CPU contention from an earlier abandoned candidate's
    still-running background thread), the timeout fires and trials 1-6's
    results are thrown away too, even though they finished fine. That's the
    "abandon and lose everything" behaviour you saw with the lasso
    candidate — this is the OS-round-robin fix you were asking about,
    scoped to what's actually possible here.

    Why this can't be a true OS-level context-switch/resume: round robin
    scheduling works because the OS only has to save/restore a fixed,
    small amount of state (registers, stack pointer) that it fully owns.
    Resuming a hung numpy/sklearn/BLAS computation mid-flight would require
    snapshotting arbitrary C-level memory state mid-computation (possible
    in principle via CRIU, but it operates on whole OS processes, not
    threads — and this codebase deliberately uses a threading backend,
    not multiprocessing, because process-spawning from a background thread
    is what caused earlier hangs; see the comment above the "threading"
    joblib backend by the old search call). So instead of pausing and
    resuming the SAME computation, this checkpoints between independent
    trials: each hyperparameter draw is its own bounded fit+score, and the
    best-scoring trial that ACTUALLY completed is kept regardless of what
    happens to slower trials after it.

    Trade-off vs. the HalvingRandomSearchCV it replaces: no successive-
    halving (each trial always fits on the same data/folds, not an
    increasing subsample schedule), so for the SAME n_iter this typically
    costs a bit more wall-clock time per trial. In exchange, a timeout now
    degrades gracefully (fewer trials evaluated) instead of catastrophically
    (zero trials usable).

    Returns:
        {"best_params": dict, "best_score": float|None,
         "trials_completed": int, "trials_attempted": int,
         "trials_planned": int, "trial_errors": int,
         "first_trial_error": str|None}
        best_params uses the BARE estimator's own param names (no "model__"
        prefix) — it's meant to be applied directly via
        clone(estimator).set_params(**best_params) on the raw estimator, not
        re-fed into a Pipeline. best_score is None (and best_params is {}) only if every attempted
        trial errored or timed out — callers should treat that the same as
        the old TimeoutError/Exception path (fall back to fixed hyperparameters).
        first_trial_error is the first trial's failure reason (exception
        message, or a note that every CV fold silently returned NaN) —
        None only if at least one trial actually scored. Exists so a
        candidate that fails ALL its trials has an explanation attached
        instead of just a bare trial_errors count, for any model on any
        dataset, not only the ones where this happened to get investigated.

    on_trial_done: optional callback(trial_idx: int, n_planned: int,
    best_score: float|None, elapsed: float) -> None, invoked after EVERY
    attempted trial (success, error, or abandoned-on-timeout). Previously
    this function emitted nothing between "Tuning X (N trials, K-fold CV)…"
    and the final result, so a slow candidate (e.g. a model whose per-trial
    fit cost is much higher than its neighbors) went dead-silent in the live
    log for as long as its entire tuning budget — indistinguishable from a
    genuine hang even though the search was completing trials the whole
    time. This callback exists so callers can surface real per-trial
    progress instead.
    """
    if oversample_train_folds:
        # X, y must be the PRE-oversampling data; oversampling happens inside each training fold only.
        cv = _oversampled_fold_splits(cv, X, y, random_state)
    candidates = list(ParameterSampler(param_distribution, n_iter=n_iter, random_state=random_state))
    best_score: Optional[float] = None
    best_params: Dict[str, Any] = {}
    trials_completed = 0
    trials_attempted = 0
    trial_errors = 0
    # The actual exception text used to be discarded the moment trial_errors
    # was incremented — every caller downstream (the run-wide warning, the
    # HTML report, the control-experiment CSV) only ever saw a bare count
    # with no explanation, for ANY model family on ANY dataset. Keeping the
    # first one here is enough to answer "why did every trial for this
    # candidate fail" without changing the trial loop's control flow at all.
    first_trial_error: Optional[str] = None
    # Distinguishes WHY trials_completed can end up < trials_planned:
    #   - the overall search deadline was hit cleanly BEFORE starting a new
    #     trial (the `if remaining <= 0: break` below) — every trial that
    #     did run finished and released its thread; nothing is left behind.
    #   - a trial's own thread.join(timeout=...) expired WHILE that trial's
    #     thread was still alive (below) — that thread is NOT killed (see
    #     this function's docstring: "keeps running in the background using
    #     CPU until it finishes or the process exits") and is now orphaned,
    #     competing for BLAS/OpenMP threads with whatever the caller runs
    #     next.
    # Only the second case is a live hazard the caller needs to react to —
    # conflating the two (as returning just trials_completed/trials_planned
    # does) is what let tuning_plan's fit_n_jobs back-off (the
    # `except TimeoutError: fit_n_jobs = 1` a few hundred lines down) go
    # untriggered for this checkpointed path even when a trial genuinely
    # got abandoned mid-flight, letting oversubscribed native-thread work
    # silently pile up across the rest of a run. This is the most likely
    # cause of the Windows access-violation crashes (exit code 3221225477)
    # seen partway through a long cell — always mid-tuning, always after
    # several other models had already trained in the same process.
    thread_abandoned = False
    search_start = time.time()

    for raw_params in candidates:
        remaining = deadline - time.time()
        if remaining <= 0:
            # Out of budget before even starting this trial — stop here.
            # Every trial before this one that already completed is still
            # intact in best_params/best_score; nothing already checkpointed
            # is lost.
            break
        trials_attempted += 1
        # PATCH: ParameterSampler + scipy distributions hand back numpy scalars
        # (e.g. np.float64 from loguniform). Some estimator/version combos
        # (seen: CatBoost) re-wrap a float param in __init__, so sklearn.clone()'s
        # "constructor must not modify params" identity check fails with
        # "Cannot clone object ... does not set or modifies parameter learning_rate"
        # and EVERY trial scores NaN. Native python scalars pass that check.
        raw_params = {
            k: (v.item() if isinstance(v, np.generic) else (v.tolist() if isinstance(v, np.ndarray) else v))
            for k, v in raw_params.items()
        }
        # BUG FIX: raw_params, sampled straight from `param_distribution`,
        # already carries the pipeline-qualified "model__" prefix — that's
        # how TUNING_PARAM_DISTRIBUTIONS is defined (e.g. "model__n_estimators"),
        # specifically so it can be passed straight into a Pipeline's
        # set_params(). Re-adding another "model__" here produced keys like
        # "model__model__colsample_bytree"; Pipeline.set_params() splits on
        # the FIRST "__" (step "model", remaining "model__colsample_bytree")
        # and forwards that literal remaining string as a kwarg to the leaf
        # estimator. Most sklearn estimators reject unknown kwargs outright
        # (silently failing every tuning trial for those model families —
        # first_trial_error would show "Invalid parameter model__<x> for
        # estimator <Model>"), but XGBoost's sklearn wrapper accepts and
        # silently stores arbitrary kwargs, forwards them to the Booster,
        # and only warns at train time — "Parameters: { "model__colsample_bytree",
        # ... } are not used." That warning is XGBoost quietly training with
        # its DEFAULT hyperparameters every trial, discarding the sampled
        # ones entirely. Use raw_params (single prefix) directly.
        outcome: Dict[str, Any] = {}

        def _target(_params=raw_params) -> None:
            try:
                trial_pipeline = clone(pipeline_builder()).set_params(**_params)
                with joblib.parallel_backend("threading", n_jobs=n_jobs):
                    scores = cross_val_score(
                        trial_pipeline, X, y, cv=cv, n_jobs=n_jobs, error_score=np.nan,
                        scoring=scoring,
                    )
                outcome["scores"] = scores
            except Exception as exc:  # noqa: BLE001 — handed back to caller's thread, not raised here
                outcome["error"] = exc

        thread = threading.Thread(target=_target, daemon=True)
        thread.start()
        # Capped at TUNING_MAX_TRIAL_SECONDS, not just `remaining` — a lone
        # pathological trial otherwise inherits however much of the whole
        # model's tuning slice happens to be left, which can be minutes, and
        # can consume it entirely before this abandonment check ever fires
        # (see TUNING_MAX_TRIAL_SECONDS's definition).
        thread.join(timeout=max(min(remaining, TUNING_MAX_TRIAL_SECONDS), 0.1))
        if thread.is_alive():
            # This ONE trial is abandoned — same can't-truly-kill-a-thread
            # caveat as _fit_with_timeout (it keeps running in the
            # background using CPU until it finishes or the process exits)
            # — but every earlier trial's result is already recorded above
            # and is returned as-is. The deadline is spent either way, so
            # stop attempting further trials too.
            thread_abandoned = True
            if first_trial_error is None and trials_completed == 0:
                first_trial_error = (
                    f"trial {trials_attempted} did not finish within "
                    f"{max(min(remaining, TUNING_MAX_TRIAL_SECONDS), 0.1):.0f}s "
                    f"(per-trial cap {TUNING_MAX_TRIAL_SECONDS}s / remaining tuning budget {remaining:.0f}s) "
                    "and was abandoned"
                )
            if on_trial_done is not None:
                try:
                    # the abandoned trial did NOT finish; report only trials that did
                    on_trial_done(max(trials_attempted - 1, 0), len(candidates), best_score, time.time() - search_start)
                except Exception:  # noqa: BLE001 — a broken progress callback must not break tuning
                    pass
            break
        if "error" in outcome:
            trial_errors += 1
            if first_trial_error is None:
                exc = outcome["error"]
                first_trial_error = f"{type(exc).__name__}: {exc}"
        else:
            scores = outcome.get("scores")
            if scores is None or np.all(np.isnan(scores)):
                trial_errors += 1
                if first_trial_error is None:
                    # cross_val_score(error_score=np.nan) swallows the
                    # per-fold exception itself, so there's no message to
                    # relay here — but "every fold failed silently" is
                    # still strictly more actionable than an unexplained
                    # count, so record that this is what happened.
                    first_trial_error = (
                        "all CV folds returned NaN (error_score=np.nan "
                        "suppressed the underlying per-fold exception)"
                    )
            else:
                mean_score = float(np.nanmean(scores))
                trials_completed += 1
                if best_score is None or mean_score > best_score:
                    best_score = mean_score
                    # Strip the "model__" pipeline-step prefix before storing.
                    # raw_params is keyed for Pipeline.set_params() (the
                    # search/CV use above); but this function's returned
                    # best_params is applied by callers directly to the BARE
                    # estimator — clone(estimator).set_params(**best_params)
                    # in tuning_plan below, and the generated-code preview in
                    # _generate_training_code() — both of which need the
                    # estimator's own param names ("colsample_bytree"), not
                    # the pipeline-qualified ones ("model__colsample_bytree").
                    # Keeping the prefix here was the second half of the same
                    # bug that made the trial loop above double-prefix.
                    best_params = {
                        (k[len("model__"):] if k.startswith("model__") else k): v
                        for k, v in raw_params.items()
                    }
        if on_trial_done is not None:
            try:
                on_trial_done(trials_attempted, len(candidates), best_score, time.time() - search_start)
            except Exception:  # noqa: BLE001 — a broken progress callback must not break tuning
                pass

    return {
        "best_params": best_params,
        "best_score": best_score,
        "trials_completed": trials_completed,
        "trials_attempted": trials_attempted,
        "trials_planned": len(candidates),
        "trial_errors": trial_errors,
        "first_trial_error": first_trial_error,
        "thread_abandoned": thread_abandoned,
    }


def compute_tuning_budget_seconds(
    n_rows: int,
    n_models: int,
    n_features: int = 0,
    n_text_features: int = 0,
) -> float:
    """Total tuning wall-clock budget for this run. Scales up with dataset
    size up to TUNING_SEARCH_MAX_ROWS — beyond that, the search itself is
    bounded to a subsample (see TUNING_SEARCH_MAX_ROWS / the tuning loop in
    _train_supervised_candidates), so search cost stops growing with row
    count and the budget shouldn't keep inflating for THAT reason either.

    It also scales with feature complexity (see _tuning_complexity_factor):
    row count alone isn't a reliable proxy for per-fit cost — a dataset with
    few rows but many mixed numeric/categorical/text columns can be just as
    slow to fit as a much larger simple one, and previously got the same
    tight budget as a narrow dataset of the same row count. This is what
    was silently degrading every non-trivial-width run to untuned fallback
    defaults regardless of model family.

    Still guaranteed to be at least enough to give every candidate its
    TUNING_MIN_PER_MODEL_SECONDS floor, and capped at
    TUNING_WALLCLOCK_BUDGET_MAX_SECONDS scaled by the same complexity
    factor, so a run can still never balloon unboundedly — just further
    when the feature shape actually warrants it."""
    effective_rows = min(n_rows, TUNING_SEARCH_MAX_ROWS)
    complexity_factor = _tuning_complexity_factor(n_features, n_text_features)
    scaled = (
        TUNING_WALLCLOCK_BUDGET_SECONDS
        * max(1.0, effective_rows / 20_000)
        * complexity_factor
    )
    scaled = max(scaled, TUNING_MIN_PER_MODEL_SECONDS * max(n_models, 1) * complexity_factor)
    return min(scaled, TUNING_WALLCLOCK_BUDGET_MAX_SECONDS * complexity_factor)

# The extra cross_val_score() pass in _train_supervised_candidates is NOT
# used to pick the winner — the held-out test split already does that. It
# only decorates the leaderboard with a cv_mean/cv_std for transparency.
# Past this many rows, paying for a full extra CV re-fit per candidate is
# pure overhead with no user-facing benefit proportional to its cost, so it
# is skipped — same "graceful degrade" pattern tuning_plan() already uses.
TRANSPARENCY_CV_MAX_ROWS = 50_000

# Train-vs-test gap on the primary metric beyond which a candidate is flagged
# as overfitting in the leaderboard/code snippet. Expressed in the same units
# as the metric itself (e.g. 0.10 == 10 percentage points for accuracy/f1/r2).
# Only meaningful for BOUNDED_MAX_METRICS (see below) — a fixed absolute
# amount is exactly "10 percentage points" for a 0-1 metric, but has no
# comparable meaning for a scale-dependent metric like rmse/mae, where 0.10
# could be trivial (target ranges in the thousands) or enormous (target
# ranges in the 0-1s). Scale-dependent metrics use OVERFIT_GAP_THRESHOLD_RELATIVE
# instead — see the branch in the overfitting check below.
OVERFIT_GAP_THRESHOLD = 0.10

# Relative train-vs-test degradation (as a fraction of the train score)
# beyond which a scale-dependent metric (rmse, mae, mape, ...) is flagged as
# overfitting. 0.10 == test error is >10% worse than train error. Using a
# ratio instead of an absolute gap makes the flag comparable across datasets
# regardless of the target variable's units/magnitude — an absolute 0.10 gap
# is huge for a target scaled 0-1 and noise-level for a target scaled 0-1000.
OVERFIT_GAP_THRESHOLD_RELATIVE = 0.30

# Max columns a polynomial/interaction expansion may create before it is auto-disabled.
POLY_MAX_PROJECTED_COLUMNS = 200

# Floor for the relative-gap denominator so a near-perfect train fit
# (train_score ~ 0) doesn't produce a division blow-up / spurious huge
# relative gap from float noise alone.
OVERFIT_RELATIVE_GAP_EPS = 1e-6

# A train/test gap measured on a small test split is mostly sampling noise.
# The thresholds below are widened by sqrt(REF/n_test), capped, so a 41-row
# test set is judged against a looser bar than a 5,000-row one. Never narrows.
OVERFIT_REFERENCE_TEST_ROWS = 500
OVERFIT_MAX_SCALE = 2.0


def overfit_threshold_scale(n_test: Optional[int]) -> float:
    if not n_test or n_test <= 0:
        return 1.0
    return float(min(OVERFIT_MAX_SCALE, max(1.0, math.sqrt(OVERFIT_REFERENCE_TEST_ROWS / n_test))))

# Metrics whose scale is a bounded, "higher is strictly better on a
# comparable 0-1 axis" number — accuracy/f1/precision/recall/roc_auc/
# silhouette/explained_variance all qualify. Deliberately excludes
# scale-dependent error metrics (rmse, mae, mape) and unbounded ones
# (lift, score), where an absolute "this is low" floor has no fixed,
# metric-agnostic meaning. Underfitting detection below only runs for
# metrics in this set; the overfitting check below uses this same set to
# decide whether to apply OVERFIT_GAP_THRESHOLD (absolute) or
# OVERFIT_GAP_THRESHOLD_RELATIVE (ratio).
BOUNDED_MAX_METRICS = {
    "accuracy", "precision", "recall", "f1", "f1_macro", "f1_micro",
    "roc_auc", "silhouette_score", "explained_variance",
}

# A bounded-metric train score below this (with test score also below it,
# and a small train/test gap) reads as underfitting rather than "this
# problem is just hard" — chosen as a generous floor (a coin-flip-level
# model on a 0-1 metric is well under this) to avoid false positives on
# genuinely difficult datasets.
UNDERFIT_SCORE_FLOOR = 0.55

# Keys match the model names produced by build_candidate_estimators(). Every
# param is prefixed "model__" because tuning runs against the full pipeline
# (preprocessor + reducer + estimator), not the bare estimator.
HYPERPARAMETER_SEARCH_SPACES: Dict[str, Dict[str, Any]] = {
    "logistic_regression": {"model__C": loguniform(1e-3, 1e2)},
    "decision_tree": {
        "model__max_depth": [3, 5, 8, 12, 16, None],
        "model__min_samples_leaf": randint(1, 20),
    },
    "random_forest": {
        "model__n_estimators": randint(100, 500),
        "model__max_depth": [None, 5, 10, 20, 30],
        "model__min_samples_leaf": randint(1, 10),
        # "None" removed from max_features (was ["sqrt", "log2", None]):
        # max_features=None makes every split consider ALL features instead
        # of a random sqrt/log2-sized subset — that's both the whole point
        # of Random Forest's decorrelation AND, on a wide one-hot-encoded
        # feature space (e.g. adult.csv's native-country/education/
        # occupation columns expanding to 100+ columns), an easy 10-40x
        # slowdown per split. Paired with a large sampled n_estimators
        # (up to 500) and unbounded max_depth, that combination is exactly
        # the kind of single pathological trial TUNING_MAX_TRIAL_SECONDS's
        # docstring warns about — one that blows the 60s per-trial cap,
        # gets abandoned (its thread keeps running in the background,
        # un-killable), and then degrades every candidate trained after it
        # in the same process for the rest of the run. Traced from a live
        # adult.csv run where random_forest's very first tuning trial ate
        # its full 60s trial cap and was abandoned, then its fallback fit
        # ALSO exceeded its 180s budget — almost certainly this trial.
        "model__max_features": ["sqrt", "log2"],
    },
    "gradient_boosting": {
        "model__n_estimators": randint(100, 400),
        "model__max_depth": randint(2, 6),
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__subsample": uniform(0.6, 0.4),
    },
    "adaboost": {
        "model__n_estimators": randint(50, 300),
        "model__learning_rate": loguniform(1e-2, 1e0),
    },
    "svc_rbf": {
        "model__C": loguniform(1e-2, 1e2),
        "model__gamma": loguniform(1e-4, 1e0),
    },
    "knn": {
        "model__n_neighbors": randint(3, 25),
        "model__weights": ["uniform", "distance"],
    },
    "mlp": {
        "model__alpha": loguniform(1e-5, 1e-1),
        "model__learning_rate_init": loguniform(1e-4, 1e-1),
        "model__hidden_layer_sizes": [(64, 32), (128, 64), (100,), (64,)],
    },
    "xgboost": {
        "model__n_estimators": randint(100, 400),
        "model__max_depth": randint(3, 9),
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.6, 0.4),
    },
    "lightgbm": {
        "model__n_estimators": randint(100, 400),
        "model__num_leaves": randint(15, 127),
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__subsample": uniform(0.6, 0.4),
    },
    "catboost": {
        "model__iterations": randint(100, 300),
        "model__depth": randint(4, 8),
        "model__learning_rate": loguniform(0.01, 0.3),
    },
    # -- regression counterparts --
    "ridge": {"model__alpha": loguniform(1e-3, 1e2)},
    "lasso": {"model__alpha": loguniform(1e-3, 1e1)},
    "elasticnet": {
        "model__alpha": loguniform(1e-3, 1e1),
        "model__l1_ratio": uniform(0.0, 1.0),
    },
    "decision_tree_regressor": {
        "model__max_depth": [3, 5, 8, 12, 16, None],
        "model__min_samples_leaf": randint(1, 20),
    },
    "random_forest_regressor": {
        "model__n_estimators": randint(100, 500),
        "model__max_depth": [None, 5, 10, 20, 30],
        "model__min_samples_leaf": randint(1, 10),
        "model__max_features": ["sqrt", "log2", None],
    },
    "gradient_boosting_regressor": {
        "model__n_estimators": randint(100, 400),
        "model__max_depth": randint(2, 6),
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__subsample": uniform(0.6, 0.4),
    },
    "adaboost_regressor": {
        "model__n_estimators": randint(50, 300),
        "model__learning_rate": loguniform(1e-2, 1e0),
    },
    "svr": {
        "model__C": loguniform(1e-2, 1e2),
        "model__gamma": loguniform(1e-4, 1e0),
        "model__epsilon": uniform(0.01, 0.3),
    },
    "knn_regressor": {
        "model__n_neighbors": randint(3, 25),
        "model__weights": ["uniform", "distance"],
    },
    "mlp_regressor": {
        "model__alpha": loguniform(1e-5, 1e-1),
        "model__learning_rate_init": loguniform(1e-4, 1e-1),
        "model__hidden_layer_sizes": [(64, 32), (128, 64), (100,), (64,)],
    },
    "xgboost_regressor": {
        "model__n_estimators": randint(100, 400),
        "model__max_depth": randint(3, 9),
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.6, 0.4),
    },
    "lightgbm_regressor": {
        "model__n_estimators": randint(100, 400),
        "model__num_leaves": randint(15, 127),
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__subsample": uniform(0.6, 0.4),
    },
    "catboost_regressor": {
        "model__iterations": randint(100, 300),
        "model__depth": randint(4, 8),
        "model__learning_rate": loguniform(0.01, 0.3),
    },
}


def get_param_distribution(model_name: str) -> Optional[Dict[str, Any]]:
    """RandomizedSearchCV param distribution for a model name, or None if
    the model isn't worth tuning (e.g. linear_regression has no meaningful
    hyperparameters, and OvR/clustering/anomaly/reduction candidates are
    left on their fixed defaults for now)."""
    return HYPERPARAMETER_SEARCH_SPACES.get(model_name)


def tuning_plan(
    n_rows: int,
    n_models: int,
    n_features: int = 0,
    n_text_features: int = 0,
) -> Tuple[int, int]:
    """Decides (n_iter, cv_folds) for RandomizedSearchCV. Scales down as the
    dataset, candidate count, or feature complexity grows. Only returns
    (0, 0) — meaning "skip tuning" — below TUNING_MIN_ROWS (too few rows for
    CV folds to be reliable) or above an extreme candidate-count ceiling.
    Very large datasets used to be cut off entirely above 200k rows, which
    meant NO tuning at all rather than a smaller amount — a small amount of
    tuning is still more accurate than none, and the per-model wall-clock
    floor (TUNING_MIN_PER_MODEL_SECONDS) combined with the scaled-up total
    budget from compute_tuning_budget_seconds() keeps this safe even at
    large n.

    n_features/n_text_features trim n_iter the same way n_models > 6 already
    does — row count used to be the only signal here, but a dataset with few
    rows and many mixed numeric/categorical/text columns costs just as much
    per fit as a much larger narrow one, and was hitting the exact same
    trial/fold count as a simple dataset of the same row count, then timing
    out mid-search on every candidate (see compute_tuning_budget_seconds's
    matching complexity scaling, which grows the budget on the other side of
    this same trade-off)."""
    if n_rows < TUNING_MIN_ROWS:
        return 0, 0
    if n_models > 20:
        return 0, 0
    if n_rows > 200_000:
        n_iter, cv = 3, 2
    elif n_rows > 50_000:
        n_iter, cv = 6, 2
    elif n_rows > 10_000:
        n_iter, cv = 10, 3
    elif n_rows > 2_000:
        n_iter, cv = 15, 3
    else:
        n_iter, cv = 20, 4
    if n_models > 6:
        # Several candidates share the same total budget, so trim trials per
        # model rather than let total tuning time multiply. The per-model
        # wall-clock floor (not this trial count) is what now guarantees
        # every candidate still gets tuned at all.
        n_iter = max(3, int(n_iter * 6 / n_models))
    complexity_factor = _tuning_complexity_factor(n_features, n_text_features)
    if complexity_factor > 1.0:
        # Same idea as the n_models trim above: fewer/cheaper trials per
        # candidate rather than the same trial count silently timing out
        # every candidate on wide/mixed-type datasets. cv_folds is trimmed
        # too (min 2 — HalvingRandomSearchCV needs at least 2 to work at
        # all) since fold count multiplies fit count directly.
        n_iter = max(3, int(n_iter / complexity_factor))
        # Small/mid data = affordable fits, and 2-fold CV trains on half the data, which makes the
        # 'best' config mostly noise. Keep >=4 folds (<=1k rows) / >=3 folds (<=10k rows); trim trials instead.
        _min_cv = 4 if n_rows <= 1000 else (3 if n_rows <= 10_000 else 2)
        cv = max(_min_cv, int(round(cv / complexity_factor)))
    if n_rows <= 10_000:
        # 6 random candidates barely explores a search space; on small data fits are
        # cheap, and the per-model wall-clock deadline still bounds total time.
        n_iter = max(n_iter, TUNING_MIN_TRIALS)
    # Opt-in reduced-budget profile (control_experiment.py --tuning-profile fast). Applied LAST so it also
    # overrides the TUNING_MIN_TRIALS floor above. Must be reported in the paper as a changed protocol.
    if os.environ.get("AUTOML_TUNING_PROFILE", "").strip().lower() == "fast":
        n_iter = min(n_iter, int(os.environ.get("AUTOML_FAST_N_ITER", "5")))
        cv = max(2, min(cv, int(os.environ.get("AUTOML_FAST_CV", "3"))))   # splitters need cv >= 2
    return n_iter, cv


def _train_supervised_candidates(state: AutoMLState) -> None:
    # No .copy() here: `df` is only ever read via .drop() (which itself
    # returns a new frame, never mutating the original) or plain column
    # access below. Copying the whole DataFrame on every training run was
    # pure overhead, scaling with dataset size for no benefit.
    df = state["dataframe"]
    target_column = state["target_column"]
    selected_task = state["selected_task"]
    # Goal-ordered metric list (see supervisor.py) — select_primary_metric() uses
    # this to rank/tune/pick a winner on whatever metric the stated goal named,
    # falling back to PRIMARY_METRIC_BY_TASK[selected_task] when empty/no match.
    metrics_plan = state.get("metrics_plan") or []
    feature_df = df.drop(columns=[target_column, *state.get("dropped_features", [])], errors="ignore")
    if feature_df.shape[1] == 0:
        raise ValueError(
            f"No usable feature columns for target '{target_column}': the dataset has "
            f"{df.shape[1]} column(s) in total and dropped_features={state.get('dropped_features', [])}. "
            "Either the file has only the target column, every other column was dropped as an ID/leakage "
            "column, or the file was parsed with the wrong delimiter."
        )
    state["feature_columns"] = feature_df.columns.tolist()
    feature_schema = infer_feature_schema(feature_df)
    defaults = build_training_defaults(feature_df, feature_schema)

    strategy = preprocessing_strategy_from_state(state)
    preprocessor, groups = build_preprocessor(feature_df, strategy)

    # Dynamic preprocessing: scale-insensitive (tree-based) models get a
    # variant of the same pipeline with scaling/normalization switched off,
    # instead of inheriting the shared scaling decision unconditionally.
    # Only build the second variant if scaling would actually differ —
    # avoids a wasted rebuild when scaling_method is already "none".
    needs_unscaled_variant = strategy.get("scaling_method", "standard") != "none" or strategy.get("normalization")
    if needs_unscaled_variant:
        unscaled_strategy = {**strategy, "scaling_method": "none", "normalization": False}
        unscaled_preprocessor, _ = build_preprocessor(feature_df, unscaled_strategy)
    else:
        unscaled_preprocessor = preprocessor

    # Per-family categorical encoding: ordinal/frequency codes impose a fake
    # order on nominal columns, which is fine for trees but handicaps
    # linear/kernel/neural models. Scale-sensitive candidates therefore always
    # get one-hot (rare levels folded); tree candidates keep the supervisor's
    # choice. Set state["per_family_encoding"]=False to reproduce the old
    # single-encoding behaviour for an ablation.
    _sup_encoding = strategy.get("encoding_type", "onehot")
    _per_family_encoding = bool(state.get("per_family_encoding", True)) and _sup_encoding != "onehot"
    if _per_family_encoding:
        onehot_preprocessor, _ = build_preprocessor(feature_df, {**strategy, "encoding_type": "onehot"})
        state["encoding_by_family"] = {"tree_models": _sup_encoding, "linear/kernel/neural_models": "onehot"}
    else:
        onehot_preprocessor = preprocessor
        state["encoding_by_family"] = {"all_models": _sup_encoding}

    imbalance_handling = state.get("imbalance_handling", "none") if _task_is_classification(selected_task) else "none"
    estimators = build_candidate_estimators(
        selected_task,
        state.get("model_families", []),
        imbalance_handling,
        selected_models=state.get("selected_models"),
        n_rows=len(feature_df),
    )
    if imbalance_handling == "class_weight_balanced":
        state["class_weight_coverage"] = class_weight_coverage(estimators)

    polynomial_features = state.get("polynomial_features") or {}
    if state.get("feature_interactions") and not polynomial_features.get("enabled"):
        polynomial_features = {"enabled": True, "degree": 2}
    if polynomial_features.get("enabled"):
        # Degree-d expansion of n numeric columns yields sum_{k=1..d} C(n+k-1, k) columns. On wide
        # numeric data (e.g. 36 -> 702) every fit/tuning trial slows down dramatically for little gain.
        _n_num = int(feature_df.select_dtypes(include="number").shape[1])
        _deg = int(polynomial_features.get("degree", 2) or 2)
        _projected = sum(math.comb(_n_num + k - 1, k) for k in range(1, _deg + 1))
        if _projected > POLY_MAX_PROJECTED_COLUMNS:
            _record_hard_correction(
                state, field="polynomial_features", was=f"enabled (degree {_deg}, ~{_projected} columns)",
                now="disabled",
                reason=(f"expanding {_n_num} numeric columns would create ~{_projected} columns "
                        f"(limit {POLY_MAX_PROJECTED_COLUMNS}); fits and tuning would become impractically slow"),
            )
            polynomial_features = {"enabled": False, "degree": _deg}
            state["polynomial_features"] = polynomial_features
            state["feature_interactions"] = False
            state["feature_engineering_plan"] = [
                p for p in (state.get("feature_engineering_plan") or [])
                if not re.search(r"polynomial|interaction", str(p), re.I)
            ]
    fsel_plan = dict(state.get("feature_selection_plan") or {})
    if fsel_plan.get("enabled") and fsel_plan.get("method") == "select_k_best":
        requested_k = int(fsel_plan.get("k", 20) or 20)
        # Frequency/ordinal encoding maps each raw column to exactly one
        # encoded column, so the raw feature count IS the true post-encoding
        # bound. One-hot encoding can expand the column count, so it isn't
        # safe to clamp against the raw count in that case — the real bound
        # there isn't known until after the encoder is fit.
        encoding_type = state.get("encoding_type", "onehot")
        if encoding_type in {"frequency", "ordinal"}:
            max_available = len(feature_df.columns)
            if requested_k > 0 and max_available > 0 and requested_k >= max_available:
                # k >= number of features keeps every column, i.e. SelectKBest does nothing.
                # Switch it OFF (rather than clamp to "keep all") so the report cannot claim a
                # top-k selection happened, and so one-hot candidates (more columns after
                # encoding) are not silently filtered by a k that was a no-op for the others.
                fsel_plan["enabled"] = False
                fsel_plan["k"] = max_available
                state["feature_selection_plan"] = fsel_plan
                state["feature_selection_effective"] = "none (requested k >= feature count; no columns removed)"
                state.setdefault("hard_corrections", []).append({
                    "field": "feature_selection_plan",
                    "was": f"select_k_best, k={requested_k}",
                    "now": "disabled (no-op)",
                    "reason": (
                        f"Requested top-{requested_k} feature selection, but only {max_available} feature(s) "
                        "exist, so it would have kept every column. Disabled so the report does not claim a "
                        "selection step that removed nothing. Only the always-on variance filter "
                        "(drops constant columns) remains."
                    ),
                })

    feature_selector_template = build_feature_selector(selected_task, state.get("feature_selection_plan"))

    # Duplicate/near-duplicate feature rows (see preprocess_data_node ->
    # analyze_duplicate_rows) must never be split across train and test:
    # an identical row on both sides lets a model "recognize" it at eval
    # time instead of generalizing, which inflates every reported metric
    # without the model actually being better. group_aware_train_test_split
    # keeps every occurrence of a given feature pattern on one side of the
    # split, so this protection applies whether or not duplicates were kept
    # (duplicate_handling == "keep") or already dropped.
    if selected_task == "multilabel_classification":
        y = prepare_supervised_target(selected_task, df[target_column])
        X_train, X_test, y_train, y_test = group_aware_train_test_split(
            feature_df,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=False,
        )
    else:
        y = prepare_supervised_target(selected_task, df[target_column])
        # Guard against unparseable/missing targets: prepare_supervised_target()
        # coerces regression targets via pd.to_numeric(errors="coerce"), which
        # silently turns bad values into NaN instead of raising. Left unfiltered,
        # every downstream model's .fit() call dies on "Input y contains NaN" —
        # this is what was happening across the whole candidate list. Drop those
        # rows here (before the split, so train and test are both clean) and log
        # exactly how many were dropped instead of failing every model silently.
        valid_mask = y.notna() if not isinstance(y, pd.DataFrame) else y.notna().all(axis=1)
        if not valid_mask.any():
            # Every row failed — this is not "some messy rows", it's almost
            # always the wrong column being resolved as the target, or a
            # task/column type mismatch (e.g. regression selected for a
            # non-numeric column). Fail loudly here with the actual column
            # name/dtype/sample instead of letting group_aware_train_test_split
            # raise sklearn's generic "n_samples=0" error further down, which
            # gives no clue what's actually wrong.
            raw = df[target_column]
            sample_vals = raw.dropna().astype(str).head(5).tolist()
            raise ValueError(
                f"Target column '{target_column}' has no usable values for task "
                f"'{selected_task}' — every row was dropped after coercion. "
                f"Column dtype: {raw.dtype}, sample raw values: {sample_vals!r}. "
                "This usually means the wrong column was resolved as the target "
                "(check target_column_hint / the supervisor's target_column choice) "
                "or the selected task doesn't match this column's actual data type "
                "(e.g. regression was chosen for a non-numeric column)."
            )
        if not valid_mask.all():
            n_dropped = int((~valid_mask).sum())
            state["n_target_rows_dropped"] = n_dropped
            state["n_rows_before_target_filter"] = int(len(valid_mask))
            feature_df = feature_df.loc[valid_mask]
            y = y.loc[valid_mask]
            _warn(
                state,
                f"Dropped {n_dropped} row(s) with missing/non-numeric target values "
                "before training (target could not be used for model fitting).",
            )
        if selected_task in {"binary_classification", "multiclass_classification"} and isinstance(y, pd.Series):
            # Classes with only a handful of rows cannot be stratified, cross-validated or scored
            # meaningfully (a 1-row class shows up in neither fold). Merge them into one bucket,
            # but only when that is a small minority of rows - otherwise leave the target alone.
            _min_rows = max(5, int(state.get("cv_folds", 5) or 5))
            _counts = y.value_counts()
            _rare = _counts[_counts < _min_rows].index.tolist()
            if _rare and len(_counts) - len(_rare) >= 1 and float(_counts[_rare].sum()) / max(len(y), 1) <= 0.2:
                y = y.where(~y.isin(_rare), "other_rare")
                _record_hard_correction(
                    state, field="target_rare_classes", was=f"{len(_rare)} class(es) with <{_min_rows} rows",
                    now="merged into 'other_rare'",
                    reason="classes this small cannot be stratified or cross-validated reliably",
                )
                if y.nunique() == 2 and selected_task == "multiclass_classification":
                    selected_task = "binary_classification"
        can_stratify = _task_is_classification(selected_task) and getattr(y, "nunique", lambda: 0)() > 1
        X_train, X_test, y_train, y_test = group_aware_train_test_split(
            feature_df,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=can_stratify,
        )

    # Pre-oversampling copy of the training split, used for the transparency CV pass:
    # oversampled duplicates would otherwise land in both CV folds and inflate scores.
    X_train_cv, y_train_cv = X_train, y_train

    # Random oversampling of the training fold only (never the held-out test set).
    if _task_is_classification(selected_task) and imbalance_handling == "oversample":
        X_train, y_train = maybe_oversample(X_train, y_train, imbalance_handling, state)

    _log_target, _target_skew = _should_log_transform_target(
        selected_task, y_train, bool(state.get("enable_target_log_transform", True))
    )
    state["target_transform"] = "log1p" if _log_target else "none"
    state["target_skew_train"] = _target_skew
    if _log_target:
        _trace(
            state, "Target transform: log1p",
            f"Training-split target skew = {_target_skew} (> {LOG_TARGET_SKEW_THRESHOLD}) and non-negative, so "
            "models are fit on log1p(y) and predictions are mapped back with expm1. All reported RMSE/MAE/R2 "
            "are on the original scale.",
        )

    trained = []
    rejected = []

    reducer_name = "pca" if state.get("dimensionality_reduction_plan") else "passthrough"
    reducer = _maybe_sparse_reducer(groups, reducer_name)

    cv_splitter = build_cv_splitter(state, selected_task, n_rows=len(X_train_cv))

    # Real per-model progress, mapped into the 0.35–0.65 band the frontend
    # already reserves for "training" between preprocessing and evaluation.
    total_models = len(estimators)
    PROGRESS_START, PROGRESS_END = 0.35, 0.65
    _emit_progress(
        state, PROGRESS_START,
        f"Training {total_models} candidate model{'s' if total_models != 1 else ''}…",
        "log-step",
    )

    # Hyperparameter tuning setup. Every candidate gets its own fair slice of
    # a total budget that scales with dataset size (compute_tuning_budget_seconds),
    # rather than all candidates racing against one shared deadline in
    # insertion order. `tuning_time_bank` carries forward unused time from
    # candidates that finish under their slice, so the total budget still
    # isn't wasted — but `TUNING_MIN_PER_MODEL_SECONDS` guarantees no
    # candidate is ever reduced to zero tuning time just because of where it
    # sits in `estimators`. `run_hard_deadline` is an absolute ceiling so a
    # run can never balloon past TUNING_WALLCLOCK_BUDGET_MAX_SECONDS total,
    # no matter how the bank accumulates.
    tuning_enabled = state.get("enable_hyperparameter_tuning", True)
    # Feature complexity (column count, and text columns specifically) feeds
    # both the trial/fold count (tuning_plan) and the total time budget
    # (compute_tuning_budget_seconds) — see _tuning_complexity_factor's
    # docstring for why row count alone under-budgeted wide/mixed-type
    # datasets and silently forced every candidate to fall back to defaults.
    n_feature_cols = len(feature_df.columns)
    n_text_cols = len(groups.get("text", []))
    tuning_complexity_factor = _tuning_complexity_factor(n_feature_cols, n_text_cols)
    tuning_n_iter, tuning_cv = (
        tuning_plan(len(X_train), total_models, n_feature_cols, n_text_cols)
        if tuning_enabled else (0, 0)
    )
    total_tuning_budget = (
        compute_tuning_budget_seconds(len(X_train), total_models, n_feature_cols, n_text_cols)
        if tuning_enabled else 0.0
    )
    per_model_tuning_slice = (total_tuning_budget / total_models) if total_models else 0.0
    tuning_time_bank = 0.0
    run_hard_deadline = time.time() + TUNING_WALLCLOCK_BUDGET_MAX_SECONDS * tuning_complexity_factor
    # Threads can't be forcibly killed (see _fit_search_with_timeout /
    # _fit_with_timeout docstrings), so once anything in this run times out,
    # its abandoned thread keeps burning CPU in the background. Piling more
    # work on top of that thread is what turned one timed-out candidate into
    # a run-wide stall in a previous incident. Once a timeout happens, every
    # subsequent candidate in this run backs off further to single-threaded
    # fits — slower, but bounded and won't compound.
    #
    # Starts at TRAINING_OUTER_SEARCH_N_JOBS rather than -1 or the full
    # TRAINING_CPU_CAP: every individual model's own n_jobs/thread_count
    # (see build_candidate_estimators) now takes its own balanced share of
    # the same cap, TRAINING_INNER_MODEL_N_JOBS, rather than being fixed at
    # a flat 1. Giving the outer layer the whole cap while pinning the inner
    # layer at 1 avoided the original "-1 nested inside -1" multiplicative
    # oversubscription, but it also meant the inner layer got no parallelism
    # at all — which measurably slowed fits down rather than speeding them
    # up. Splitting the cap between both layers (product ≈ TRAINING_CPU_CAP)
    # keeps the oversubscription fix while letting both layers actually work.
    fit_n_jobs = TRAINING_OUTER_SEARCH_N_JOBS

    for model_idx, (model_name, estimator) in enumerate(estimators.items()):
        pct_before = PROGRESS_START + (PROGRESS_END - PROGRESS_START) * (model_idx / max(total_models, 1))
        _emit_progress(state, pct_before, f"Training {model_name}…", "log-step")
        candidate_start = time.time()
        # This candidate's own deadline: its guaranteed slice plus whatever
        # earlier candidates left unused, floored so it's never starved and
        # capped by the absolute run-wide ceiling.
        model_tuning_budget = max(
            per_model_tuning_slice + tuning_time_bank,
            TUNING_MIN_PER_MODEL_SECONDS if tuning_enabled else 0.0,
        )
        tuning_stage_start = time.time()
        tuning_deadline = min(tuning_stage_start + model_tuning_budget, run_hard_deadline)
        try:
            estimator_instance = clone(estimator)
            reducer_instance = clone(reducer) if reducer != "passthrough" else "passthrough"
            _skip_fsel = (model_name in SCALE_INSENSITIVE_MODEL_NAMES) and not FEATURE_SELECTION_FOR_TREES
            model_fsel_template = "passthrough" if _skip_fsel else feature_selector_template
            feature_selector = clone(model_fsel_template) if model_fsel_template != "passthrough" else "passthrough"
            if feature_selector_template == "passthrough":
                fsel_note = "none (selection not enabled for this run)"
            elif _skip_fsel:
                fsel_note = "none (skipped for tree/boosting models: univariate selection can drop features trees use)"
            else:
                _fp = state.get("feature_selection_plan") or {}
                fsel_note = f"{_fp.get('method', 'select_k_best')} (k={_fp.get('k')})"
            model_scaling_applied = model_name not in SCALE_INSENSITIVE_MODEL_NAMES and needs_unscaled_variant
            if model_name not in SCALE_INSENSITIVE_MODEL_NAMES:
                preprocessor_for_model = onehot_preprocessor
            else:
                preprocessor_for_model = unscaled_preprocessor
            pipeline = build_pipeline(
                clone(preprocessor_for_model),
                estimator_instance,
                reducer=reducer_instance,
                polynomial_features=polynomial_features,
                feature_selector=feature_selector,
                log_target=_log_target,
            )

            param_distribution = get_param_distribution(model_name) if tuning_enabled else None
            best_params: Dict[str, Any] = {}
            tuning_performed = False
            tuning_trials = 0
            tuning_skipped_reason: Optional[str] = None

            if not tuning_enabled:
                tuning_skipped_reason = "disabled_for_run"
            elif not param_distribution:
                tuning_skipped_reason = "no_search_space"
            elif tuning_n_iter <= 0:
                tuning_skipped_reason = "dataset_size_out_of_range"
            elif time.time() >= tuning_deadline:
                tuning_skipped_reason = "budget_exhausted"

            if param_distribution and tuning_n_iter > 0 and time.time() < tuning_deadline:
                try:
                    _emit_progress(
                        state, pct_before,
                        f"Tuning {model_name} ({tuning_n_iter} trials, {tuning_cv}-fold CV)…",
                        "log-step",
                    )
                    # Bound the search itself to a stratified subsample once
                    # the training set gets large — search cost otherwise
                    # scales directly with row count (tuning_cv folds x
                    # tuning_n_iter candidates, each touching the full data),
                    # which is the main reason large-dataset runs got slow.
                    # Search on the PRE-oversampling split (X_train_cv is X_train when no oversampling was applied);
                    # oversample_train_folds below re-balances each training fold only, never a validation fold.
                    search_X, search_y = X_train_cv, y_train_cv
                    used_search_subsample = len(X_train_cv) > TUNING_SEARCH_MAX_ROWS
                    if used_search_subsample:
                        try:
                            strat = y_train_cv if _task_is_classification(selected_task) else None
                            search_X, _, search_y, _ = train_test_split(
                                X_train_cv, y_train_cv,
                                train_size=TUNING_SEARCH_MAX_ROWS,
                                random_state=RANDOM_STATE,
                                stratify=strat,
                            )
                        except Exception:
                            # e.g. a class too rare to stratify a subsample of
                            # this size — fall back to searching on full data
                            # rather than fail the candidate outright.
                            search_X, search_y = X_train_cv, y_train_cv
                            used_search_subsample = False
                    # "threading" backend, not the joblib/loky default: loky
                    # spawns worker PROCESSES, which is what was hanging —
                    # subprocess spawning from this background thread, on
                    # Windows, under Flask, just never completed. Threads
                    # still parallelize real work here because the actual
                    # per-fit cost is inside sklearn's compiled (Cython/BLAS)
                    # routines, which release the GIL — so this keeps full
                    # multi-core speed without ever spawning a process.
                    #
                    # Trial-by-trial checkpointed search (replaces
                    # HalvingRandomSearchCV) — see _fit_search_with_checkpointing's
                    # docstring. If time runs out partway through, this keeps
                    # whichever trials already completed instead of discarding
                    # all of them the way a single all-or-nothing search.fit()
                    # timeout used to.
                    def _pipeline_builder(
                        _preprocessor_for_model=preprocessor_for_model,
                        _estimator=estimator,
                        _reducer=reducer,
                        _polynomial_features=polynomial_features,
                        _feature_selector_template=feature_selector_template,
                        _log=_log_target,
                    ):
                        return build_pipeline(
                            clone(_preprocessor_for_model),
                            clone(_estimator),
                            reducer=clone(_reducer) if _reducer != "passthrough" else "passthrough",
                            polynomial_features=_polynomial_features,
                            feature_selector=clone(_feature_selector_template)
                            if _feature_selector_template != "passthrough" else "passthrough",
                            log_target=_log,
                        )

                    _last_trial_emit: Dict[str, float] = {"t": 0.0}

                    def _on_trial_done(trial_idx: int, n_planned: int, best_so_far: Optional[float], elapsed: float) -> None:
                        # Throttled to at most once every ~5s — with fast
                        # candidates (lasso: a handful of ms per trial) this
                        # callback fires far more often than a live log
                        # needs, and emitting every single trial would just
                        # trade "silent for 7 minutes" for "spammy for
                        # everyone else." Slow candidates (the ones this was
                        # actually built for) still get a real, current
                        # progress line at least every ~5s instead of none
                        # for their whole tuning budget.
                        now = time.time()
                        if now - _last_trial_emit["t"] < 5.0 and trial_idx < n_planned:
                            return
                        _last_trial_emit["t"] = now
                        best_str = f"{best_so_far:.4f}" if best_so_far is not None else "none yet"
                        _emit_progress(
                            state, pct_before,
                            f"Tuning {model_name}: trial {trial_idx}/{n_planned} done "
                            f"({elapsed:.0f}s elapsed) — best score so far: {best_str}",
                            "log-step",
                        )

                    _tuning_scoring = _sklearn_scoring_for_task(selected_task, metrics_plan, y=search_y)
                    # PATCH: audit trail — what the tuning search actually optimised.
                    if isinstance(_tuning_scoring, str) or _tuning_scoring is None:
                        state["tuning_scoring_used"] = _tuning_scoring
                    else:
                        _score_func = getattr(_tuning_scoring, "_score_func", None)
                        _func_name = getattr(_score_func, "__name__", "custom") if _score_func else "custom"
                        state["tuning_scoring_used"] = (
                            f"{_func_name}({getattr(_tuning_scoring, '_kwargs', {})})"
                        )
                    search_result = _fit_search_with_checkpointing(
                        _pipeline_builder,
                        param_distribution,
                        search_X, search_y,
                        cv=tuning_cv,
                        n_iter=tuning_n_iter,
                        deadline=tuning_deadline,
                        random_state=RANDOM_STATE,
                        n_jobs=fit_n_jobs,
                        on_trial_done=_on_trial_done,
                        scoring=_tuning_scoring,
                        oversample_train_folds=bool(
                            _task_is_classification(selected_task)
                            and imbalance_handling == "oversample"
                            and not (_v2_guards_enabled() and state.get("oversample_applied") is False)
                        ),
                    )
                    if search_result["best_score"] is None:
                        _no_score_msg = (
                            f"checkpointed search for {model_name} completed "
                            f"{search_result['trials_completed']} of "
                            f"{search_result['trials_planned']} planned trials, "
                            "none of which scored successfully "
                            f"(reason: {search_result.get('first_trial_error') or 'unknown'}); "
                            "falling back to fixed hyperparameters for this candidate."
                        )
                        # Only a genuine timeout keeps the TimeoutError path (which
                        # also drops fit_n_jobs to 1 for the abandoned thread).
                        # Trial errors / NaN scores go to the generic handler so the
                        # report says "tuning_failed", not "tuning_timed_out".
                        if search_result.get("thread_abandoned") or time.time() >= tuning_deadline:
                            raise TimeoutError(_no_score_msg)
                        raise RuntimeError(_no_score_msg)
                    if search_result["trials_completed"] < search_result["trials_planned"]:
                        _warn(
                            state,
                            f"Hyperparameter tuning for {model_name} ran out of its "
                            f"{model_tuning_budget:.0f}s budget after "
                            f"{search_result['trials_completed']} of "
                            f"{search_result['trials_planned']} planned trials — "
                            "using the best hyperparameters found among the "
                            "trials that finished, instead of discarding them.",
                        )
                    if search_result.get("thread_abandoned"):
                        # A trial thread was left running in the background
                        # (see _fit_search_with_checkpointing's
                        # thread_abandoned docstring) — same hazard the
                        # `except TimeoutError: fit_n_jobs = 1` branch below
                        # backs off for, just reached via a path that
                        # returns normally instead of raising. Back off here
                        # too, or every later candidate in this run keeps
                        # launching full-n_jobs threaded work on top of that
                        # orphaned thread, which is what the Windows
                        # access-violation crashes traced back to.
                        _warn(
                            state,
                            f"A tuning trial for {model_name} was abandoned while still "
                            "running in the background — backing off to single-threaded "
                            "fits for the rest of this run so later candidates don't stack "
                            "more threaded work on top of it.",
                        )
                        fit_n_jobs = 1
                    best_params = {
                        k: (v if not isinstance(v, (np.integer, np.floating)) else v.item())
                        for k, v in search_result["best_params"].items()
                    }
                    tuning_performed = True
                    tuning_trials = search_result["trials_completed"]
                    if used_search_subsample:
                        # The search above only ever saw the bounded
                        # subsample, so search.best_estimator_ was fit on
                        # that subsample too — refit the winning
                        # hyperparameters on the FULL training set before
                        # this candidate is evaluated. This is the one extra
                        # full-data fit per tuned candidate; everything more
                        # expensive (the search itself) stayed bounded.
                        estimator_instance = clone(estimator).set_params(**best_params)
                        pipeline = build_pipeline(
                            clone(preprocessor_for_model),
                            estimator_instance,
                            reducer=clone(reducer) if reducer != "passthrough" else "passthrough",
                            polynomial_features=polynomial_features,
                            feature_selector=clone(feature_selector_template) if feature_selector_template != "passthrough" else "passthrough",
                            log_target=_log_target,
                        )
                        with joblib.parallel_backend("threading", n_jobs=fit_n_jobs):
                            _fit_with_timeout(
                                lambda: pipeline.fit(X_train, y_train),
                                timeout_seconds=_fallback_fit_timeout_seconds(model_name, run_hard_deadline),
                            )
                    else:
                        # The checkpointed search only scores each trial via
                        # cross_val_score (no single "winning fold's fitted
                        # estimator" to reuse, unlike HalvingRandomSearchCV's
                        # best_estimator_) — so refit best_params on the full
                        # training data here, same as the used_search_subsample
                        # branch above.
                        estimator_instance = clone(estimator).set_params(**best_params)
                        pipeline = build_pipeline(
                            clone(preprocessor_for_model),
                            estimator_instance,
                            reducer=clone(reducer) if reducer != "passthrough" else "passthrough",
                            polynomial_features=polynomial_features,
                            feature_selector=clone(feature_selector_template) if feature_selector_template != "passthrough" else "passthrough",
                            log_target=_log_target,
                        )
                        with joblib.parallel_backend("threading", n_jobs=fit_n_jobs):
                            _fit_with_timeout(
                                lambda: pipeline.fit(X_train, y_train),
                                timeout_seconds=_fallback_fit_timeout_seconds(model_name, run_hard_deadline),
                            )
                except TimeoutError as tune_timeout:
                    _warn(state, f"Hyperparameter tuning for {model_name} timed out, using defaults: {tune_timeout}")
                    # _warn() only appends to state["warnings"] silently — it
                    # never reaches the live SSE progress stream, so this
                    # reason (including first_trial_error, when every trial
                    # errored rather than merely running out of time — see
                    # the "none of which scored successfully (reason: ...)"
                    # message above) was invisible in the live log, showing
                    # up only as a dead-end "best score so far: none yet".
                    # Mirror it to the live log too so a run in progress is
                    # actually diagnosable, not just the after-the-fact report.
                    _emit_progress(state, pct_before, f"{model_name}: tuning failed — {tune_timeout}", "log-error")
                    tuning_skipped_reason = "tuning_timed_out"
                    # The abandoned search thread is still running — back off
                    # to single-threaded fits for the rest of this run so we
                    # don't stack more n_jobs=-1 work on top of it.
                    fit_n_jobs = 1
                    pipeline = build_pipeline(
                        clone(preprocessor_for_model),
                        clone(estimator),
                        reducer=clone(reducer) if reducer != "passthrough" else "passthrough",
                        polynomial_features=polynomial_features,
                        feature_selector=clone(feature_selector_template) if feature_selector_template != "passthrough" else "passthrough",
                        log_target=_log_target,
                    )
                    with joblib.parallel_backend("threading", n_jobs=fit_n_jobs):
                        _fit_with_timeout(
                            lambda: pipeline.fit(X_train, y_train),
                            timeout_seconds=_fallback_fit_timeout_seconds(model_name, run_hard_deadline),
                        )
                except Exception as tune_exc:
                    _warn(state, f"Hyperparameter tuning failed for {model_name}, using defaults: {tune_exc}")
                    # See the matching comment in the TimeoutError branch
                    # above — same visibility gap, same fix.
                    _emit_progress(state, pct_before, f"{model_name}: tuning failed — {tune_exc}", "log-error")
                    tuning_skipped_reason = "tuning_failed"
                    pipeline = build_pipeline(
                        clone(preprocessor_for_model),
                        clone(estimator),
                        reducer=clone(reducer) if reducer != "passthrough" else "passthrough",
                        polynomial_features=polynomial_features,
                        feature_selector=clone(feature_selector_template) if feature_selector_template != "passthrough" else "passthrough",
                        log_target=_log_target,
                    )
                    with joblib.parallel_backend("threading", n_jobs=fit_n_jobs):
                        _fit_with_timeout(
                            lambda: pipeline.fit(X_train, y_train),
                            timeout_seconds=_fallback_fit_timeout_seconds(model_name, run_hard_deadline),
                        )
            else:
                with joblib.parallel_backend("threading", n_jobs=fit_n_jobs):
                    _fit_with_timeout(
                        lambda: pipeline.fit(X_train, y_train),
                        timeout_seconds=_fallback_fit_timeout_seconds(model_name, run_hard_deadline),
                    )

            # Bank whatever this candidate didn't use from its slice (or, if
            # it ran over — e.g. a single tuning fit that legitimately takes
            # longer than its slice — subtract the overrun from what's
            # banked forward). This is what lets early, fast candidates
            # (e.g. logistic_regression) hand their spare time to slower
            # ones later in the loop (e.g. mlp, catboost) instead of that
            # time just being lost, while TUNING_MIN_PER_MODEL_SECONDS still
            # guarantees every later candidate a tuning attempt even if the
            # bank has been fully spent or gone negative.
            tuning_stage_elapsed = time.time() - tuning_stage_start
            tuning_time_bank += per_model_tuning_slice - tuning_stage_elapsed

            y_pred = pipeline.predict(X_test)
            y_proba = pipeline.predict_proba(X_test) if hasattr(pipeline, "predict_proba") else None
            metrics = compute_supervised_metrics(selected_task, y_test, y_pred, y_proba)
            eval_data = build_candidate_eval_data(selected_task, y_test, y_pred, y_proba, feature_df=X_test)

            # Optional extra cross-validation pass, purely for transparency in the
            # leaderboard — the held-out test split above still drives model choice.
            # Skipped past TRANSPARENCY_CV_MAX_ROWS (see constant above) since its
            # cost scales with dataset size while its value here doesn't. Runs on
            # joblib's threading backend (see note by the tuning search above) —
            # parallel across folds without spawning processes, so it can't hang
            # sandwiched between two per-model progress emits, so parallelizing it
            # doesn't interfere with the per-model live progress log.
            # Guarded by the same wall-clock budget as tuning (previously
            # unguarded, so this pass ran in full for every candidate no
            # matter how much time tuning had already used) and skipped for
            # models whose .fit() already runs its own internal CV
            # (SVC(probability=True) does 5-fold Platt calibration per fit),
            # since stacking an outer CV loop on top of that multiplies cost
            # for very little added transparency value.
            _cv_fold_scores = None
            if (
                cv_splitter is not None
                and len(feature_df) <= TRANSPARENCY_CV_MAX_ROWS
                and model_name not in TRANSPARENCY_CV_SKIP_MODEL_NAMES
                and time.time() < run_hard_deadline
            ):
                try:
                    cv_pipeline = build_pipeline(
                        clone(preprocessor_for_model),
                        clone(estimator_instance),
                        reducer=clone(reducer) if reducer != "passthrough" else "passthrough",
                        polynomial_features=polynomial_features,
                        feature_selector=clone(model_fsel_template) if model_fsel_template != "passthrough" else "passthrough",
                        log_target=_log_target,
                    )
                    # scoring=None means accuracy for classifiers, which sat next to an F1-macro test
                    # score in reports and looked inconsistent. For classification, CV with the run's
                    # own primary metric; regression keeps the default (R^2).
                    _cv_scoring = None
                    if selected_task in {"binary_classification", "multiclass_classification"}:
                        try:
                            _cv_scoring = _sklearn_scoring_for_task(selected_task, state.get("metrics_plan"), y)
                        except Exception:
                            _cv_scoring = None
                    with joblib.parallel_backend("threading", n_jobs=fit_n_jobs):
                        cv_scores = cross_val_score(
                            cv_pipeline, X_train_cv, y_train_cv,
                            cv=cv_splitter,
                            scoring=_cv_scoring,
                            n_jobs=fit_n_jobs,
                        )
                    _cv_fold_scores = [round(float(v), 6) for v in np.asarray(cv_scores, dtype=float)]
                    metrics["cv_mean_score"] = round(float(np.mean(cv_scores)), 6)
                    metrics["cv_std_score"] = round(float(np.std(cv_scores)), 6)
                except Exception:
                    pass

            fit_seconds = round(time.time() - candidate_start, 4)
            primary_metric_name, primary_metric_value = select_primary_metric(selected_task, metrics, metrics_plan)

            # Train-set predictions purely for the overfitting diagnostic below
            # (the held-out test split above still drives model choice/ranking).
            y_train_pred = pipeline.predict(X_train)
            y_train_proba = pipeline.predict_proba(X_train) if hasattr(pipeline, "predict_proba") else None
            train_metrics = compute_supervised_metrics(selected_task, y_train, y_train_pred, y_train_proba)
            _, train_score = select_primary_metric(selected_task, train_metrics, metrics_plan)

            metric_direction = METRIC_OPTIMIZATION.get(primary_metric_name, "max")
            gap = (train_score - primary_metric_value) if metric_direction == "max" else (primary_metric_value - train_score)
            is_bounded_metric = primary_metric_name in BOUNDED_MAX_METRICS
            # Overfitting check branches on metric scale:
            #   - Bounded [0,1]-ish "goodness" metrics (accuracy/f1/r2/...) use the
            #     absolute OVERFIT_GAP_THRESHOLD — 0.10 there really does mean
            #     "10 percentage points", a fixed, metric-agnostic amount.
            #   - Scale-dependent error metrics (rmse/mae/mape) have no such fixed
            #     meaning for an absolute 0.10 — it's huge for a target scaled 0-1
            #     and noise for a target scaled 0-1000. Those use a RELATIVE gap
            #     (test error vs train error, as a fraction of train error) against
            #     OVERFIT_GAP_THRESHOLD_RELATIVE instead, so the flag is comparable
            #     across datasets regardless of the target variable's units.
            relative_gap = None
            _n_test_rows = len(y_test) if hasattr(y_test, "__len__") else None
            _of_scale = overfit_threshold_scale(_n_test_rows)
            if isinstance(gap, (int, float)) and isinstance(train_score, (int, float)):
                if is_bounded_metric:
                    overfitting_detected = gap > OVERFIT_GAP_THRESHOLD * _of_scale
                else:
                    relative_gap = gap / max(abs(train_score), OVERFIT_RELATIVE_GAP_EPS)
                    overfitting_detected = relative_gap > OVERFIT_GAP_THRESHOLD_RELATIVE * _of_scale
            else:
                overfitting_detected = False
            # Underfitting: train score is ALSO poor, not just close to the
            # test score (a small gap alone can just mean "generalizes
            # fine"). Only checked for bounded [0,1]-ish "goodness" metrics
            # (BOUNDED_MAX_METRICS) — for scale-dependent error metrics like
            # rmse/mae or unbounded ones like lift, "low" has no fixed,
            # metric-agnostic meaning, so this check is skipped for those
            # rather than guessing at a threshold.
            underfitting_detected = (
                is_bounded_metric
                and isinstance(train_score, (int, float))
                and isinstance(primary_metric_value, (int, float))
                and train_score < UNDERFIT_SCORE_FLOOR
                and primary_metric_value < UNDERFIT_SCORE_FLOOR
                and isinstance(gap, (int, float))
                and abs(gap) <= OVERFIT_GAP_THRESHOLD
            )
            if overfitting_detected:
                if is_bounded_metric:
                    diagnosis = (
                        f"⚠️ Overfitting detected — train {primary_metric_name}="
                        f"{train_score:.4f} vs test {primary_metric_name}={primary_metric_value:.4f} "
                        f"(gap {gap:.4f} exceeds the {OVERFIT_GAP_THRESHOLD * _of_scale:.3f} threshold"
                        f"{f', widened for a small {_n_test_rows}-row test set' if _of_scale > 1 else ''})."
                    )
                else:
                    diagnosis = (
                        f"⚠️ Overfitting detected — train {primary_metric_name}="
                        f"{train_score:.4f} vs test {primary_metric_name}={primary_metric_value:.4f} "
                        f"(test error is {relative_gap:.1%} worse than train error, exceeding the "
                        f"{OVERFIT_GAP_THRESHOLD_RELATIVE * _of_scale:.0%} relative threshold"
                        f"{f', widened for a small {_n_test_rows}-row test set' if _of_scale > 1 else ''})."
                    )
            elif underfitting_detected:
                diagnosis = (
                    f"⚠️ Underfitting detected — both train ({train_score:.4f}) and test "
                    f"({primary_metric_value:.4f}) {primary_metric_name} are low, with only a "
                    f"{gap:.4f} gap between them. The model isn't capturing enough signal even on "
                    "training data."
                )
            else:
                diagnosis = "No overfitting or underfitting signal detected on the train/test gap."
            fit_diag = {
                "train_score": train_score,
                "test_score": primary_metric_value,
                "gap": round(gap, 6) if isinstance(gap, (int, float)) else gap,
                "gap_relative": round(relative_gap, 6) if isinstance(relative_gap, (int, float)) else None,
                "n_test_rows": _n_test_rows,
                "threshold_scale": round(_of_scale, 3),
                "overfitting_detected": overfitting_detected,
                "underfitting_detected": underfitting_detected,
                "diagnosis": diagnosis,
            }

            code_snippet = generate_model_code_snippet(
                model_key=model_name,
                target_column=target_column,
                best_params=best_params,
                metrics=metrics,
                train_score=train_score,
                primary_metric=primary_metric_name,
                primary_score=primary_metric_value,
                overfitting_detected=fit_diag["overfitting_detected"],
            )
            # {} for non-tree/boosting models — see _extract_feature_importance.
            # Populates the `feature_importance` field that app.py has always
            # read off best_candidate but that nothing previously wrote to.
            feature_importance = _extract_feature_importance(pipeline, feature_df.columns.tolist(), X_ref=X_train)
            _est_final = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else None
            if feature_importance:
                importance_kind = "tree_importance" if hasattr(_est_final, "feature_importances_") else "standardized_coefficient_magnitude"
            else:
                importance_kind = None
            linear_coefficients = _extract_linear_coefficients(
                pipeline, feature_df.columns.tolist(), getattr(_est_final, "classes_", None), X_ref=X_train)
            model_size_bytes = _estimate_model_size_bytes(pipeline)
            trained.append(
                {
                    "name": model_name,
                    "task": selected_task,  
                    "pipeline": pipeline,
                    "fit_seconds": fit_seconds,
                    "metrics": metrics,
                    "primary_metric": primary_metric_name,
                    "primary_score": primary_metric_value,
                    "feature_schema": feature_schema,
                    "training_defaults": defaults,
                    "feature_columns": feature_df.columns.tolist(),
                    "groups": groups,
                    "best_params": best_params,
                    "tuning_performed": tuning_performed,
                    "tuning_trials": tuning_trials,
                    "tuning_cv_folds": tuning_cv if tuning_performed else 0,
                    "tuning_skipped_reason": None if tuning_performed else tuning_skipped_reason,
                    "scaling_applied": model_scaling_applied,
                    "eval_data": eval_data,
                    "cv_fold_scores": _cv_fold_scores,
                    "code_snippet": code_snippet,
                    # Train/test gap on the primary metric — kept as a fallback
                    # generalization signal for compute_reliability_score() when
                    # a candidate has no cv_mean_score/cv_std_score (transparency
                    # CV pass skipped/unavailable for it).
                    "fit_diagnostics": fit_diag,
                    # Top-10 {feature: importance} for tree/boosting models,
                    # {} otherwise. See _extract_feature_importance.
                    "feature_importance": feature_importance,
                    "importance_kind": importance_kind,
                    "feature_selection_applied": fsel_note,
                    "cv_protocol": "train_split_only",
                    "linear_coefficients": linear_coefficients,
                    # Serialized pipeline size in bytes, or None if it couldn't
                    # be computed. See _estimate_model_size_bytes.
                    "model_size_bytes": model_size_bytes,
                }
            )
            pct_after = PROGRESS_START + (PROGRESS_END - PROGRESS_START) * ((model_idx + 1) / max(total_models, 1))
            tuned_suffix = f" (tuned, {tuning_trials} trials)" if tuning_performed else ""
            if isinstance(primary_metric_value, (int, float)):
                _emit_progress(
                    state, pct_after,
                    f"{model_name} trained{tuned_suffix} — {primary_metric_name} = {primary_metric_value:.4f}",
                    "log-success",
                )
            else:
                _emit_progress(state, pct_after, f"{model_name} trained{tuned_suffix}.", "log-success")
        except Exception as exc:
            rejected.append({"name": model_name, "reason": str(exc)})
            pct_after = PROGRESS_START + (PROGRESS_END - PROGRESS_START) * ((model_idx + 1) / max(total_models, 1))
            _emit_progress(state, pct_after, f"{model_name} failed to train — {exc}", "log-error")

    state["trained_candidates"] = trained
    state["rejected_candidates"] = rejected


def _train_clustering_candidates(state: AutoMLState) -> None:
    df = state["dataframe"]  # read-only below; no copy needed
    feature_df = df.drop(columns=state.get("dropped_features", []), errors="ignore")

    # Geography-aware clustering: if the goal is about location/region and the data has
    # lat/lon columns, cluster on unit-sphere coordinates only (not every column).
    _goal = (state.get("user_goal") or "").lower()
    _geo_words = ("geograph", "location", "region", "spatial", "zone", "hotspot", "coordinate",
                  "latitude", "longitude", "lat/", "map", "area", "place", "where", "epicent",
                  "country", "territor", "proximity", "nearby", "geo")
    _goal_geo = any(k in _goal for k in _geo_words)
    _cl_cols = {str(c).lower() for c in feature_df.columns}
    _has_ll = bool({"latitude", "lat"} & _cl_cols) and bool({"longitude", "lon", "lng", "long"} & _cl_cols)
    # No goal at all + a dataset that is basically coordinates -> geographic too.
    if _goal_geo or (not _goal.strip() and _has_ll and len(_cl_cols) <= 6):
        _cols = {str(c).lower(): c for c in feature_df.columns}
        _lat = next((_cols[k] for k in ("latitude", "lat") if k in _cols), None)
        _lon = next((_cols[k] for k in ("longitude", "lon", "lng", "long") if k in _cols), None)
        if _lat is not None and _lon is not None:
            _la = np.radians(pd.to_numeric(feature_df[_lat], errors="coerce"))
            _lo = np.radians(pd.to_numeric(feature_df[_lon], errors="coerce"))
            feature_df = pd.DataFrame({
                "geo_x": np.cos(_la) * np.cos(_lo),
                "geo_y": np.cos(_la) * np.sin(_lo),
                "geo_z": np.sin(_la),
            }, index=feature_df.index).dropna()
            _warn(state, f"Clustering used only unit-sphere coordinates derived from '{_lat}'/'{_lon}' because the goal is geographic.")

    state["feature_columns"] = feature_df.columns.tolist()
    feature_schema = infer_feature_schema(feature_df)
    defaults = build_training_defaults(feature_df, feature_schema)
    preprocessor, groups = build_preprocessor(feature_df, preprocessing_strategy_from_state(state))
    estimators = build_candidate_estimators("clustering", state.get("model_families", []))

    trained = []
    rejected = []

    for model_name, estimator in estimators.items():
        try:
            estimator_instance = clone(estimator)
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", clone(preprocessor)),
                    ("variance_filter", VarianceThreshold()),
                    ("model", estimator_instance),
                ]
            )
            labels = pipeline.fit_predict(feature_df)
            X_trans = pipeline[:-1].transform(feature_df)
            unique_labels = np.unique(labels)
            score_valid = True
            noise_frac = None
            if len(unique_labels) <= 1 or (len(unique_labels) == len(feature_df)):
                score = -1.0
                score_valid = False
            else:
                # DBSCAN marks noise as -1: score only the clustered points.
                mask = labels != -1
                if not mask.all():
                    noise_frac = float(1 - mask.mean())
                if mask.sum() > 1 and len(np.unique(labels[mask])) > 1:
                    score = float(silhouette_score(X_trans[mask], labels[mask]))
                else:
                    score, score_valid = -1.0, False
            metrics = {
                "silhouette_score": round(score, 6),
                "silhouette_valid": score_valid,
                "can_assign_new_rows_to_cluster": bool(hasattr(pipeline, "predict")),
                "supports_prediction": bool(hasattr(pipeline, "predict")),
            }
            if noise_frac is not None:
                metrics["noise_fraction"] = round(noise_frac, 4)
            trained.append(
                {
                    "name": model_name,
                    "task": "clustering",
                    "pipeline": pipeline,
                    "metrics": metrics,
                    "primary_metric": "silhouette_score",
                    "primary_score": metrics["silhouette_score"],
                    "feature_schema": feature_schema,
                    "training_defaults": defaults,
                    "feature_columns": feature_df.columns.tolist(),
                    "groups": groups,
                }
            )
        except Exception as exc:
            rejected.append({"name": model_name, "reason": str(exc)})

    state["trained_candidates"] = trained
    state["rejected_candidates"] = rejected
    _valid_scores = [t["primary_score"] for t in trained if t["metrics"].get("silhouette_valid", True)]
    if not _valid_scores or max(_valid_scores) < 0.25:
        _warn(state, "No clear cluster structure found: best silhouette is below 0.25, so treat these clusters as weak.")


def _train_anomaly_candidates(state: AutoMLState) -> None:
    df = state["dataframe"]  # read-only below; no copy needed
    feature_df = df.drop(columns=state.get("dropped_features", []), errors="ignore")
    state["feature_columns"] = feature_df.columns.tolist()
    feature_schema = infer_feature_schema(feature_df)
    defaults = build_training_defaults(feature_df, feature_schema)
    preprocessor, groups = build_preprocessor(feature_df, preprocessing_strategy_from_state(state))
    estimators = build_candidate_estimators("anomaly_detection", state.get("model_families", []))

    trained = []
    rejected = []

    for model_name, estimator in estimators.items():
        try:
            estimator_instance = clone(estimator)
            pipeline = build_pipeline(clone(preprocessor), estimator_instance, reducer="passthrough")
            pipeline.fit(feature_df)
            raw_pred = pipeline.predict(feature_df)
            anomaly_rate = float((raw_pred == -1).mean()) if len(raw_pred) else 0.0
            score = 1.0 - abs(anomaly_rate - 0.05)
            metrics = {"score": round(score, 6), "anomaly_rate": round(anomaly_rate, 6)}
            trained.append(
                {
                    "name": model_name,
                    "task": "anomaly_detection",
                    "pipeline": pipeline,
                    "metrics": metrics,
                    "primary_metric": "score",
                    "primary_score": metrics["score"],
                    "feature_schema": feature_schema,
                    "training_defaults": defaults,
                    "feature_columns": feature_df.columns.tolist(),
                    "groups": groups,
                }
            )
        except Exception as exc:
            rejected.append({"name": model_name, "reason": str(exc)})

    state["trained_candidates"] = trained
    state["rejected_candidates"] = rejected


def _train_reduction_candidates(state: AutoMLState) -> None:
    df = state["dataframe"]  # read-only below; no copy needed
    feature_df = df.drop(columns=state.get("dropped_features", []), errors="ignore")
    state["feature_columns"] = feature_df.columns.tolist()
    feature_schema = infer_feature_schema(feature_df)
    defaults = build_training_defaults(feature_df, feature_schema)
    preprocessor, groups = build_preprocessor(feature_df, preprocessing_strategy_from_state(state))
    estimators = build_candidate_estimators("dimensionality_reduction", state.get("model_families", []))

    trained = []
    rejected = []

    for model_name, reducer_name in estimators.items():
        try:
            reducer = _maybe_sparse_reducer(groups, reducer_name)
            reducer_instance = clone(reducer) if reducer != "passthrough" else "passthrough"
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", clone(preprocessor)),
                    ("variance_filter", VarianceThreshold()),
                    ("reducer", reducer_instance),
                ]
            )
            transformed = pipeline.fit_transform(feature_df)
            reducer_step = pipeline.named_steps["reducer"]
            explained_variance = getattr(reducer_step, "explained_variance_ratio_", None)
            if explained_variance is None:
                metric_value = 0.0
            else:
                metric_value = float(np.sum(explained_variance))
            metrics = {"explained_variance": round(metric_value, 6), "n_components": int(getattr(transformed, "shape", [0, 0])[1])}
            trained.append(
                {
                    "name": model_name,
                    "task": "dimensionality_reduction",
                    "pipeline": pipeline,
                    "metrics": metrics,
                    "primary_metric": "explained_variance",
                    "primary_score": metrics["explained_variance"],
                    "feature_schema": feature_schema,
                    "training_defaults": defaults,
                    "feature_columns": feature_df.columns.tolist(),
                    "groups": groups,
                }
            )
        except Exception as exc:
            rejected.append({"name": model_name, "reason": str(exc)})

    state["trained_candidates"] = trained
    state["rejected_candidates"] = rejected


def train_candidate_models_node(state: AutoMLState) -> AutoMLState:
    _append_workflow(state, "train_candidate_models")

    if state.get("errors"):
        return state

    task = state["selected_task"]
    if task in UNSUPPORTED_ADVANCED_TASKS:
        return state

    if _task_has_supervision(task):
        _train_supervised_candidates(state)
    elif task == "clustering":
        _train_clustering_candidates(state)
    elif task == "anomaly_detection":
        _train_anomaly_candidates(state)
    elif task == "dimensionality_reduction":
        _train_reduction_candidates(state)
    else:
        _error(state, f"Unsupported task for training: {task}")

    if not state.get("trained_candidates"):
        _why = "; ".join(
            f"{r.get('name')}: {str(r.get('reason'))[:200]}" for r in state.get("rejected_candidates", [])
        )
        _error(state, "No candidate model could be trained successfully." + (f" Rejected: {_why}" if _why else ""))

    return state


def evaluate_models_node(state: AutoMLState) -> AutoMLState:
    _append_workflow(state, "evaluate_models")
    leaderboard = []

    # Local import to avoid a top-of-file circular import (model_recommender
    # already imports nothing from workflow, but workflow imports several
    # things from model_recommender locally elsewhere in this file for the
    # same reason — see generate_pipeline_explanation below).
    from graph.model_recommender import interpretability_label

    for candidate in state.get("trained_candidates", []):
        leaderboard.append(
            {
                "name": candidate["name"],
                "task": candidate["task"],
                "fit_seconds": candidate.get("fit_seconds"),
                "metrics": candidate["metrics"],
                "primary_metric": candidate["primary_metric"],
                "primary_score": candidate["primary_score"],
                "best_params": candidate.get("best_params", {}),
                "tuning_performed": candidate.get("tuning_performed", False),
                "tuning_trials": candidate.get("tuning_trials", 0),
                "tuning_cv_folds": candidate.get("tuning_cv_folds", 0),
                "tuning_skipped_reason": candidate.get("tuning_skipped_reason"),
                "tuning_status": (
                    "tuned" if candidate.get("tuning_performed")
                    else f"not_tuned:{candidate.get('tuning_skipped_reason') or 'unspecified'}"
                ),
                "scaling_applied": candidate.get("scaling_applied"),
                # Per-model test-set predictions/residuals/confusion-matrix/roc,
                # so the frontend can chart ANY trained model, not just the winner.
                "eval_data": candidate.get("eval_data", {}),
                "code_snippet": candidate.get("code_snippet", ""),
                # Train/test gap fallback for compute_reliability_score() when
                # this candidate has no cv_mean_score/cv_std_score.
                "fit_diagnostics": candidate.get("fit_diagnostics", {}),
                # Plain-English overfitting/underfitting line for this
                # specific candidate — see BOUNDED_MAX_METRICS/
                # UNDERFIT_SCORE_FLOOR/OVERFIT_GAP_THRESHOLD above.
                "fit_diagnosis": (candidate.get("fit_diagnostics") or {}).get("diagnosis", ""),
                # ── Model Comparison Table columns ──────────────────────────
                # Top-10 {feature: importance} for tree/boosting models, {}
                # for every other family — see _extract_feature_importance.
                "feature_importance": candidate.get("feature_importance", {}),
                "importance_kind": candidate.get("importance_kind"),
                "linear_coefficients": candidate.get("linear_coefficients"),
                "feature_selection_applied": candidate.get("feature_selection_applied"),
                # Serialized pipeline size in bytes (memory proxy), or None.
                "model_size_bytes": candidate.get("model_size_bytes"),
                # "High"/"Medium"/"Low", from the same ranking
                # _goal_tradeoff_note uses to find an interpretable
                # alternative — see interpretability_label() in
                # graph/model_recommender.py.
                "interpretability": interpretability_label(candidate["name"]),
            }
        )

    leaderboard.sort(
        key=lambda row: candidate_sort_key(state["selected_task"], row["metrics"], state.get("metrics_plan")),
        reverse=True,
    )
    state["leaderboard"] = leaderboard
    return state


def should_go_to_fallback(state: AutoMLState) -> str:
    if state.get("trained_candidates"):
        return "compare_models"
    return "fallback_repair_node"


def fallback_repair_node(state: AutoMLState) -> AutoMLState:
    _append_workflow(state, "fallback_repair_node")
    if state["selected_task"] in UNSUPPORTED_ADVANCED_TASKS:
        return state

    _warn(state, "Running a conservative fallback training path.")

    if state["selected_task"] in {"binary_classification", "multiclass_classification"}:
        state["model_families"] = ["linear_models", "tree_models"]
        _train_supervised_candidates(state)
    elif state["selected_task"] in {"regression", "multioutput_regression"}:
        state["model_families"] = ["linear_models", "tree_models"]
        _train_supervised_candidates(state)
    elif state["selected_task"] == "clustering":
        _train_clustering_candidates(state)
    elif state["selected_task"] == "anomaly_detection":
        _train_anomaly_candidates(state)
    elif state["selected_task"] == "dimensionality_reduction":
        _train_reduction_candidates(state)

    return state


def compare_models_node(state: AutoMLState) -> AutoMLState:
    _append_workflow(state, "compare_models")
    if not state.get("trained_candidates"):
        state["model_comparison_explanation"] = "No models were successfully trained, so no comparison is available."
        return state
    try:
        from graph.model_recommender import build_per_model_explanations
        state["leaderboard"] = build_per_model_explanations(leaderboard=state.get("leaderboard", []))
    except Exception as exc:
        _warn(state, f"Could not build per-model explanations: {exc}")
    best = sorted(
        state["trained_candidates"],
        key=lambda candidate: candidate_sort_key(
            state["selected_task"], candidate["metrics"], state.get("metrics_plan")
        ),
        reverse=True,
    )[0]
    state["best_candidate"] = best
    try:
        _pc = paired_cv_comparison(
            state["trained_candidates"], best.get("name"), int(state.get("cv_folds", 5) or 5)
        )
        state["paired_comparison"] = _pc
        if _pc:
            tied = _pc["statistically_tied_with_best"]
            _trace(
                state, "Paired significance test",
                (f"{best.get('name')} is statistically tied with: {', '.join(tied)}. Do not present it as a clear winner."
                 if tied else f"{best.get('name')} is significantly better than every other candidate on CV folds.")
                + f" ({_pc['method']}, {_pc['n_fold_scores']} fold scores, alpha={_pc['alpha']}).",
            )
    except Exception as exc:
        _warn(state, f"Paired model comparison skipped: {exc}")
    leaderboard = state.get("leaderboard", [])
    if leaderboard:
        names = [row["name"] for row in leaderboard]
        winner_row = leaderboard[0]
        pretty_metric = winner_row.get("primary_metric", "score").replace("_", " ").upper()
        _trace(state, "Model comparison",
               f"Compared {', '.join(names)}. {winner_row['name']} achieved the highest {pretty_metric} "
               f"({winner_row.get('primary_score')}) — selected.",
               rule="winner = argmax(primary_metric) across all trained candidates (candidate_sort_key)")
        for idx, row in enumerate(leaderboard):
            row["trace_outcome"] = (
                f"Selected — highest {pretty_metric} among {len(leaderboard)} compared models."
                if idx == 0 else
                f"Compared against {winner_row['name']} in the final step; ranked #{idx + 1}, not selected."
            )

    # "Why this model won" explanation, generated from the already-sorted
    # leaderboard (built in evaluate_models_node, which runs before this
    # node). This also decides recommended_candidate — best_candidate above
    # is always the pure primary-metric winner, but recommended_candidate
    # may be promoted to a goal-aligned alternative when the gap is small
    # enough (see resolve_recommended_candidate in model_recommender.py).
    try:
        # Recompute recommendations from THIS run's own profile instead of trusting
        # whatever the client sent (stale recommendations from a previously loaded
        # dataset caused wrong "N rows / 1 numeric feature" text in model cards).
        try:
            from graph.model_recommender import recommend_models as _recommend_models
            _fresh_recs = _recommend_models(
                task=state["selected_task"],
                profile=state.get("dataset_profile", {}) or {},
                target_column=state.get("target_column"),
                user_goal=state.get("user_goal", ""),
                use_llm=(state.get("decision_mode", "llm") == "llm"),
            )
            if _fresh_recs:
                state["model_recommendations"] = _fresh_recs
        except Exception as _rec_exc:
            _warn(state, f"Could not recompute model recommendations server-side: {_rec_exc}")
        from graph.model_recommender import generate_model_comparison
        explanation, recommended = generate_model_comparison(
            task=state["selected_task"],
            leaderboard=state.get("leaderboard", []),
            rejected_candidates=state.get("rejected_candidates", []),
            user_goal=state.get("user_goal", ""),
            model_recommendations=state.get("model_recommendations", []),
            selected_models=state.get("selected_models", []),
        )
        state["model_comparison_explanation"] = explanation
        state["recommended_candidate"] = recommended or best
    except Exception as exc:
        _warn(state, f"Could not generate model comparison explanation: {exc}")
        state["model_comparison_explanation"] = ""
        state["recommended_candidate"] = best

    # ONE final model for the report. "Best" (top primary metric) and "Recommended"
    # (goal-aligned) used to be shown as two competing verdicts. The recommended
    # candidate IS the final answer; best is only the metric ranking.
    _final = state.get("recommended_candidate") or best
    state["final_model_name"] = _final.get("name")
    if _final.get("name") != best.get("name"):
        state["final_model_reason"] = (
            f"{_final.get('name')} is the final model: it is within the tolerance of the top-ranked model "
            f"({best.get('name')}) on the primary metric and fits the stated goal better."
        )
    else:
        state["final_model_reason"] = f"{best.get('name')} is both top-ranked on the primary metric and the final model."

    # ── Reliability / Confidence score ────────────────────────────────────
    # Fully deterministic 0-100 score for whichever model is actually being
    # surfaced to the user (recommended_candidate — which may differ from
    # best_candidate on a goal-aligned run). Built entirely from numbers
    # this run already produced: CV stability (or train/test gap as a
    # fallback), margin over the runner-up, dataset quality, and how much
    # special-case preprocessing the pipeline needed. See
    # compute_reliability_score() in model_recommender.py for the mechanics
    # of every component — nothing here is LLM-narrated.
    try:
        from graph.model_recommender import compute_reliability_score, _rank_leaderboard

        leaderboard = state.get("leaderboard", [])
        # BUGFIX: this used to sort by descending raw primary_score, which
        # is backwards for lower-is-better metrics like RMSE/MAE/MSE (it
        # would pick the model with the WORST error as the reliability
        # target). _rank_leaderboard respects each row's own metric
        # direction — see model_recommender.py for details.
        ranked_for_score = _rank_leaderboard(leaderboard)
        target = state.get("recommended_candidate") or best
        target_row = next(
            (row for row in ranked_for_score if row.get("name") == target.get("name")),
            ranked_for_score[0] if ranked_for_score else None,
        )

        fsel = state.get("feature_selection_plan") or {}
        poly = state.get("polynomial_features") or {}
        profile = state.get("dataset_profile") or {}
        preprocessing_signals = {
            "has_missing": bool(profile.get("missing_cells")),
            "duplicates_removed": state.get("duplicates_removed", 0),
            "outlier_strategy": state.get("outlier_strategy"),
            "imbalance_handling": state.get("imbalance_handling"),
            "feature_selection_plan": fsel,
            "polynomial_features": poly,
        }

        reliability = compute_reliability_score(
            task=state["selected_task"],
            ranked=ranked_for_score,
            winner=target_row,
            dataset_profile=profile,
            preprocessing_signals=preprocessing_signals,
        )
        state["reliability_report"] = reliability

        # Surface score/label directly on the matching leaderboard row too,
        # so the frontend can render it inline without a second lookup.
        if target_row is not None:
            for row in leaderboard:
                if row.get("name") == target_row.get("name"):
                    row["reliability_score"] = reliability.get("score")
                    row["reliability_label"] = reliability.get("label")

        if reliability.get("score") is not None:
            component_summary = "; ".join(
                f"{key.replace('_', ' ')}={info['score']:.2f}"
                for key, info in reliability.get("components", {}).items()
            )
            _trace(
                state, "Reliability score",
                f"{target_row.get('name') if target_row else 'the recommended model'} scored "
                f"{reliability['score']}/100 ({reliability['label']} confidence) — {component_summary}.",
                rule="reliability_score = weighted(cv_stability, margin_over_runner_up, data_quality, preprocessing_simplicity)",
            )
    except Exception as exc:
        _warn(state, f"Could not compute reliability score: {exc}")
        state["reliability_report"] = {}

    # ── Space-complexity cleanup ────────────────────────────────────────
    # Every trained candidate's FULL fitted sklearn Pipeline (some are
    # 250-tree random forests, MLPs, or kernel SVMs) plus its full per-row
    # eval_data has been sitting in state["trained_candidates"] for every
    # model family trained, not just the winner. By this point that's no
    # longer needed: evaluate_models_node already copied everything the
    # leaderboard/report/UI actually read (metrics, eval_data, code_snippet,
    # etc.) into state["leaderboard"] WITHOUT the "pipeline" object, and
    # save_pipeline_node (below) only ever reads best["pipeline"] off
    # state["best_candidate"] — never off trained_candidates, and never for
    # any non-winning model (app.py has no references to trained_candidates
    # at all). So holding every other candidate's fitted pipeline and full
    # eval_data in memory for the rest of the run's lifetime serves no
    # purpose. Trim every entry down to a few identifying fields, except the
    # one matching best_candidate's name, whose full dict (pipeline
    # included) save_pipeline_node still needs below.
    _LIGHTWEIGHT_CANDIDATE_KEYS = {"name", "task", "primary_metric", "primary_score"}
    trimmed_candidates = []
    for candidate in state.get("trained_candidates", []):
        if candidate.get("name") == best.get("name"):
            trimmed_candidates.append(candidate)
        else:
            trimmed_candidates.append(
                {k: v for k, v in candidate.items() if k in _LIGHTWEIGHT_CANDIDATE_KEYS}
            )
    state["trained_candidates"] = trimmed_candidates

    return state


LEAK_NAME_HINTS = (
    "final", "result", "outcome", "approved", "passed", "graduat", "dropout", "after", "post_",
    "resolution", "closed", "cancel", "refund", "settled", "churn", "default", "converted",
)
LEAK_DOMINANCE_IMPORTANCE = 0.20      # one feature carrying >= this share of a model's importance
# Column names that refer to a stage / time point in a process ("1st sem",
# "week 3", "month_6", "after_enrolment"). Such a column only exists once that
# stage has happened, so the model is a post-stage predictor, not an early one.
_STAGE_NAME_RE = re.compile(
    r"(\b|_)(\d+\s*(st|nd|rd|th)[\s_-]*(sem|semester|term|quarter|week|month|year|stage|phase|round)\w*"
    r"|(sem|semester|term|quarter|week|month|stage|phase|round|day)[\s_-]*\d+"
    r"|after|post|end[\s_-]of|follow[\s_-]?up)(\b|_)",
    re.IGNORECASE,
)
# Class labels that describe an in-progress state rather than a final outcome.
_IN_PROGRESS_LABEL_RE = re.compile(
    r"^(enrol+ed|pending|active|ongoing|in[\s_-]?progress|current|open|unresolved|undecided)$", re.IGNORECASE
)


def find_stage_columns(columns, target=None) -> List[str]:
    return [str(c) for c in columns if str(c) != str(target) and _STAGE_NAME_RE.search(str(c))]
LEAK_NORMALIZED_MI = 0.5              # one feature alone carrying >= this share of the target's entropy
REDUNDANT_CORR = 0.95


def build_data_diagnostics(state: AutoMLState) -> Dict[str, Any]:
    """Heuristic data diagnostics for the report: class distribution, redundant
    features, leakage RISK flags, per-class metrics. These are screens that tell a
    human what to review; none of them proves leakage or its absence."""
    out: Dict[str, Any] = {
        "class_distribution": None, "imbalance_ratio": None, "redundant_pairs": [],
        "leakage_flags": [], "per_class_metrics": [], "stage_columns": [], "in_progress_classes": [],
        "weakest_class": None,
    }
    task = state.get("selected_task")
    df = state.get("dataframe")
    tgt = state.get("target_column")
    feats = [c for c in (state.get("feature_columns") or []) if df is not None and c in df.columns]
    if df is None or tgt not in getattr(df, "columns", []) or not feats:
        return out

    is_clf = task in {"binary_classification", "multiclass_classification"}
    if is_clf:
        counts = df[tgt].dropna().astype(str).value_counts()
        if len(counts):
            out["class_distribution"] = {str(k): int(v) for k, v in counts.items()}
            out["imbalance_ratio"] = round(float(counts.max() / max(counts.min(), 1)), 2)
            out["in_progress_classes"] = [str(k) for k in counts.index if _IN_PROGRESS_LABEL_RE.match(str(k).strip())]

    num_cols = [c for c in feats if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique(dropna=True) > 1][:150]
    try:
        if len(num_cols) >= 2:
            sample = df[num_cols].sample(min(len(df), 5000), random_state=RANDOM_STATE)
            corr = sample.corr().abs()
            seen = []
            for i, a in enumerate(num_cols):
                for b in num_cols[i + 1:]:
                    v = corr.loc[a, b]
                    if pd.notna(v) and v >= REDUNDANT_CORR:
                        seen.append({"a": a, "b": b, "abs_corr": round(float(v), 3)})
            out["redundant_pairs"] = sorted(seen, key=lambda r: -r["abs_corr"])[:10]
    except Exception:
        pass

    flags: Dict[str, List[str]] = {}
    for c in feats:
        low = str(c).lower()
        if str(c) != str(tgt) and any(h in low for h in LEAK_NAME_HINTS):
            flags.setdefault(c, []).append("its name suggests it may record something that happens during or after the outcome")
    out["stage_columns"] = find_stage_columns(feats, tgt)
    for c in out["stage_columns"]:
        flags.setdefault(c, []).append(
            "its name refers to a stage or time point, so it is only known once that stage has happened"
        )
    # One reason per feature, however many models it dominates: counting each model as a
    # separate reason made any strong legitimate predictor look like a high-severity leak.
    _dominant: Dict[str, List[Tuple[str, float]]] = {}
    for row in (state.get("leaderboard") or []):
        fi = row.get("feature_importance") or {}
        for name, val in fi.items():
            try:
                v = float(val)
            except Exception:
                continue
            if v >= LEAK_DOMINANCE_IMPORTANCE:
                raw = str(name).split("__", 1)[-1]
                _dominant.setdefault(raw, []).append((str(row.get("name")), v))
    for raw, hits in _dominant.items():
        top_model, top_v = max(hits, key=lambda h: h[1])
        flags.setdefault(raw, []).append(
            f"it carries at least {LEAK_DOMINANCE_IMPORTANCE:.0%} of the importance in {len(hits)} model(s) "
            f"(up to {top_v:.0%} in {top_model})"
        )
    try:
        if is_clf and num_cols:
            from sklearn.feature_selection import mutual_info_classif
            sub = df[[tgt] + num_cols].dropna(subset=[tgt])
            if len(sub) > 3000:
                sub = sub.sample(3000, random_state=RANDOM_STATE)
            yv = sub[tgt].astype(str)
            p = yv.value_counts(normalize=True).to_numpy()
            ent = float(-(p * np.log(p)).sum())
            if ent > 0:
                Xn = sub[num_cols].apply(pd.to_numeric, errors="coerce")
                Xn = Xn.fillna(Xn.median()).fillna(0.0)
                mi = mutual_info_classif(Xn, yv, random_state=RANDOM_STATE)
                for c, m in zip(num_cols, mi):
                    if m / ent >= LEAK_NORMALIZED_MI:
                        flags.setdefault(c, []).append(
                            f"on its own it carries about {m / ent:.0%} of the information in the target"
                        )
        elif task == "regression" and num_cols:
            tv = pd.to_numeric(df[tgt], errors="coerce")
            for c in num_cols:
                r = pd.concat([pd.to_numeric(df[c], errors="coerce"), tv], axis=1).dropna().corr(method="spearman").iloc[0, 1]
                if pd.notna(r) and abs(r) >= 0.95:
                    flags.setdefault(c, []).append(f"its rank correlation with the target is {r:.2f}")
    except Exception:
        pass
    out["leakage_flags"] = [{"feature": k, "reasons": list(dict.fromkeys(v))} for k, v in flags.items()]

    best = state.get("best_candidate") or {}
    ev = best.get("eval_data") or {}
    cm, labels = ev.get("confusion_matrix"), ev.get("class_labels")
    if is_clf and cm and labels and len(cm) == len(labels):
        out["per_class_metrics"] = per_class_metrics_from_confusion(cm, labels)
        scored = [r for r in out["per_class_metrics"] if r["support"] > 0]
        if scored:
            out["weakest_class"] = min(scored, key=lambda r: r["f1"])
    return out


def build_diagnostics_notes(state: AutoMLState, diag: Dict[str, Any]) -> List[str]:
    notes: List[str] = []
    cd = diag.get("class_distribution")
    if cd:
        total = sum(cd.values())
        parts = ", ".join(f"{k}: {v} ({v / total:.0%})" for k, v in cd.items())
        notes.append(f"Class distribution - {parts}; majority/minority ratio {diag.get('imbalance_ratio')}.")
    cov = state.get("class_weight_coverage")
    if cov:
        na = cov.get("not_applied") or []
        notes.append(
            "Class-imbalance handling (balanced class weights) was applied to: "
            + (", ".join(cov.get("applied") or []) or "no model")
            + (f". It could NOT be applied to: {', '.join(na)} (no class-weight support), so these were trained unweighted."
               if na else ".")
        )
    pcm = diag.get("per_class_metrics") or []
    if pcm:
        notes.append(
            "Per-class results for the top-ranked model on the held-out test set - "
            + "; ".join(f"{r['class']}: precision {r['precision']}, recall {r['recall']}, F1 {r['f1']} (n={r['support']})" for r in pcm)
            + "."
        )
    wc = diag.get("weakest_class")
    if wc and len(pcm) > 2:
        notes.append(
            f"Weakest class: {wc['class']} (F1 {wc['f1']}, recall {wc['recall']}, n={wc['support']}). Macro F1 and accuracy "
            "average over classes and can hide this; judge the model on this class if it matters for the decision."
        )
    rp = diag.get("redundant_pairs") or []
    if rp:
        notes.append(
            "Potentially redundant features (|correlation| >= %.2f): " % REDUNDANT_CORR
            + "; ".join(f"{r['a']} ~ {r['b']} ({r['abs_corr']})" for r in rp[:5]) + "."
        )
    else:
        notes.append("No pair of numeric features had |correlation| >= %.2f, so no redundant-feature pairs were flagged." % REDUNDANT_CORR)
    sc = diag.get("stage_columns") or []
    if sc:
        notes.append(
            f"Prediction-time caveat: {len(sc)} feature(s) are tied to a stage or time point ({', '.join(sc[:6])}"
            f"{'...' if len(sc) > 6 else ''}). The model is therefore a post-stage predictor: it can only be used once "
            "those values exist, and it should not be described as an early-warning model."
        )
    lf = diag.get("leakage_flags") or []
    if lf:
        notes.append(
            "Potential leakage / prediction-time-availability risks to REVIEW (heuristic screens, not proof): "
            + "; ".join(f"{f['feature']} - {'; '.join(f['reasons'])}" for f in lf[:8]) + ". "
            "If any of these is not known at the moment a prediction is needed, the model cannot be used at that point "
            "and its reported scores overstate real-world performance."
        )
    else:
        notes.append(
            "No feature tripped the leakage screens (outcome-like names, single-feature dominance, single-feature "
            "target information). This does not prove the absence of leakage; confirm that every feature is known at prediction time."
        )
    ev = (state.get("best_candidate") or {}).get("eval_data") or {}
    n_test = (state.get("best_candidate") or {}).get("fit_diagnostics", {}).get("n_test_rows")
    lim = [
        "results come from one dataset and one train/test split, so they say little about other datasets or other splits",
        "feature importances describe how the model used the features, not causes",
    ]
    if n_test:
        lim.insert(0, f"the held-out test set has {n_test} rows, so small differences between models are within sampling noise")
    pc = state.get("paired_comparison") or {}
    if pc.get("statistically_tied_with_best"):
        lim.append("the top models are statistically tied, so the ranking should not be read as a clear winner")
    ipc = diag.get("in_progress_classes") or []
    if ipc:
        lim.append(
            f"the class(es) {', '.join(ipc)} look like an in-progress state rather than a final outcome, so part of the "
            "weak per-class score is structural (these cases have not yet resolved) and not purely a modelling failure"
        )
    notes.append("Limitations: " + "; ".join(lim) + ".")
    return notes


def build_leakage_report(state: AutoMLState, diag: Dict[str, Any]) -> Dict[str, Any]:
    """Structured payload for the report's 'Potential data leakage & limitations' section
    (app.py already forwards state['leakage_report']; nothing used to populate it)."""
    findings: List[Dict[str, str]] = []
    for f in diag.get("leakage_flags") or []:
        reasons = f.get("reasons") or []
        strong = len(reasons) >= 2
        is_stage = f.get("feature") in set(diag.get("stage_columns") or [])
        sev = "high" if len(reasons) >= 3 else ("medium" if (strong or is_stage) else "low")
        findings.append({
            "severity": sev,
            "title": f"{f.get('feature')} may not be available at prediction time",
            "detail": "Why it was flagged: " + "; ".join(reasons) + ". Confirm when this value becomes known; if it is "
                      "only known after the outcome (or late in the process), the model cannot be used earlier and "
                      "its scores overstate real-world performance.",
        })
    for p in (diag.get("redundant_pairs") or [])[:5]:
        findings.append({
            "severity": "info", "title": f"Redundant features: {p['a']} ~ {p['b']}",
            "detail": f"Absolute correlation {p['abs_corr']}. Harmless for trees, but it inflates linear-model coefficients and splits importance between the pair.",
        })
    cov = state.get("class_weight_coverage") or {}
    if cov.get("not_applied"):
        findings.append({
            "severity": "low", "title": "Class balancing not applied to every model",
            "detail": "Trained without class weights: " + ", ".join(cov["not_applied"]) + ". Their minority-class scores are not directly comparable with the weighted models.",
        })
    if diag.get("stage_columns"):
        findings.insert(0, {
            "severity": "medium", "title": "Post-stage predictor",
            "detail": "These features exist only after a stage of the process has happened: "
                      + ", ".join(diag["stage_columns"][:8]) + ". Report the model as usable from that stage onward, not earlier.",
        })
    n_flags = len(diag.get("leakage_flags") or [])
    notes = build_diagnostics_notes(state, diag)
    limitations = [n.split("Limitations: ", 1)[1].rstrip(".") for n in notes if n.startswith("Limitations: ")]
    limitations = [x.strip() for x in "; ".join(limitations).split("; ") if x.strip()]
    return {
        "summary": (
            f"{n_flags} feature(s) tripped heuristic leakage screens and need a human check of when they become known."
            if n_flags else
            "No feature tripped the heuristic leakage screens. This does not prove the absence of leakage; confirm every feature is known at prediction time."
        ),
        "findings": findings,
        "limitations": limitations,
        "checks_run": ["outcome-like column names", "stage / time-point column names", "single-feature importance dominance",
                       "single-feature information about the target", "pairwise feature correlation"],
    }


def build_methodology_notes(state: AutoMLState) -> List[str]:
    """Deterministic, fact-only evaluation notes appended verbatim to the report.
    Everything here is read from what the run actually did (never inferred)."""
    notes: List[str] = []
    nd = state.get("n_target_rows_dropped")
    if nd:
        total = state.get("n_rows_before_target_filter")
        notes.append(
            f"{nd} of {total} row(s) had a missing/non-numeric target and were DROPPED before the split "
            "(never imputed)."
        )
    tt = state.get("target_transform")
    if tt == "log1p":
        notes.append(
            f"Target was log1p-transformed for model fitting (training-split skew {state.get('target_skew_train')}); "
            "predictions are mapped back with expm1 and all RMSE/MAE/R2 are on the original scale."
        )
    ebf = state.get("encoding_by_family")
    if isinstance(ebf, dict) and "tree_models" in ebf:
        notes.append(
            f"Categorical encoding differed by model family: tree models used {ebf['tree_models']}; "
            "linear/kernel/neural models used one-hot so no false category order was imposed."
        )
    fsel = state.get("feature_selection_effective")
    if fsel:
        notes.append(f"Feature selection: {fsel}. A variance filter (constant-column removal) always runs.")
    _lb_rows = state.get("leaderboard") or []
    _fs = {r.get("name"): r.get("feature_selection_applied") for r in _lb_rows if r.get("feature_selection_applied")}
    if _fs:
        _sel = [n for n, v in _fs.items() if not str(v).startswith("none")]
        _nosel = [n for n, v in _fs.items() if str(v).startswith("none")]
        if _sel and _nosel:
            notes.append(f"Feature selection was applied to {', '.join(_sel)} and NOT to {', '.join(_nosel)} (trained on all features).")
        elif _nosel and not _sel and state.get("feature_selection_plan", {}).get("enabled"):
            notes.append("Feature selection was requested but skipped for every trained model (tree/boosting models use all features).")
    _tuned = [r for r in _lb_rows if r.get("tuning_performed")]
    if _tuned:
        _trials = sorted({int(r.get("tuning_trials") or 0) for r in _tuned})
        notes.append(
            f"Hyperparameter search used {'/'.join(str(t) for t in _trials)} random trial(s) per tuned model, which is a "
            "light search; a gap between models may shrink or grow with more tuning."
        )
    # Unequal-tuning flag: a leaderboard that mixes tuned models with models that fell back
    # to default hyperparameters (timeout / failure / budget) is not a clean model comparison.
    _status = [
        (str(r.get("name")), bool(r.get("tuning_performed")), int(r.get("tuning_trials") or 0), r.get("tuning_skipped_reason"))
        for r in _lb_rows
    ]
    _t_rows = [x for x in _status if x[1]]
    _u_rows = [x for x in _status if not x[1]]
    _best_name = str((state.get("best_candidate") or {}).get("name"))
    if _t_rows and _u_rows:
        notes.append(
            "UNEQUAL TUNING: "
            + "; ".join(f"{n} tuned ({k} trial(s))" for n, _, k, _ in _t_rows) + "; "
            + "; ".join(f"{n} NOT tuned ({why or 'unspecified'}), ran on default hyperparameters" for n, _, _, why in _u_rows)
            + f". The selected model ({_best_name}) was "
            + ("tuned" if any(n == _best_name for n, *_ in _t_rows) else "NOT tuned")
            + ". Score gaps between these models may reflect tuning effort rather than model quality, "
            "so this leaderboard is not a clean model-family comparison."
        )
    elif len(_t_rows) > 1 and len({k for _, _, k, _ in _t_rows}) > 1:
        notes.append(
            "UNEQUAL TUNING BUDGETS: models were tuned with different numbers of completed trials ("
            + ", ".join(f"{n}: {k}" for n, _, k, _ in _t_rows)
            + "), so small score differences may reflect search effort, not model quality."
        )
    _m = (state.get("best_candidate") or {}).get("metrics") or {}
    if "balanced_accuracy" in _m and state.get("selected_task") == "multiclass_classification":
        notes.append(
            "Multiclass metrics reported: accuracy, macro F1, balanced accuracy"
            + (" and one-vs-rest macro AUC" if "roc_auc_ovr" in _m else "")
            + "; per-class precision/recall/F1 are given for every model."
        )
    reps = state.get("cv_repeats") or 1
    folds = state.get("cv_folds")
    if folds and state.get("cross_validation_strategy") in {"kfold", "stratified_kfold"}:
        notes.append(
            f"Cross-validation used {folds}-fold x {reps} repeat(s) on identical folds for every model; "
            "preprocessing (imputation, outlier clipping, scaling, selection) is refit inside each fold. "
            "The CV pass runs on the training split only (the held-out test rows are never used), but "
            "hyperparameters were tuned on that same training split, so CV scores are still somewhat optimistic "
            "and the paired significance test compares models tuned on the data it scores them on."
        )
    pc = state.get("paired_comparison")
    if pc:
        tied = pc.get("statistically_tied_with_best") or []
        if tied:
            notes.append(
                f"Model ranking is NOT statistically decisive: the top model is statistically tied with "
                f"{', '.join(tied)} ({pc.get('method')}, alpha={pc.get('alpha')}). Describe it as the top-ranked, "
                "not a clear winner."
            )
        else:
            notes.append(
                "The top model is significantly better than every other candidate on paired CV folds "
                f"({pc.get('method')}, alpha={pc.get('alpha')})."
            )
    notes.append(
        "Feature importances are model-internal rankings of predictive use, not causal effects. Tree models report "
        "impurity-based importance; linear models report standardized coefficients. One-hot columns are summed "
        "back to their source column."
    )
    return notes


def explain_pipeline_node(state: AutoMLState) -> AutoMLState:
    _append_workflow(state, "explain_pipeline")
    best = state.get("best_candidate")
    if not best:
        state["pipeline_explanation"] = "No successful pipeline was available."
        return state
    try:
        from graph.model_recommender import generate_pipeline_explanation
        # Educational-only comparison of user_preprocessing_overrides (if any)
        # against the supervisor's final, independently-made decisions. No-op
        # if the user didn't supply manual overrides. Must run here, after
        # every preprocessing field is final, and before the explanation text
        # below is built so goal_alignment_notes is populated in time.
        _apply_goal_alignment_review(state)
        fsel = state.get("feature_selection_plan") or {}
        poly = state.get("polynomial_features") or {}
        removed = state.get("duplicates_removed") or 0
        found = state.get("duplicates_found") or 0
        if state.get("duplicate_handling") == "drop_duplicates":
            duplicate_summary = (
                f"{removed} duplicate row(s) detected and removed before training"
                if removed else "no duplicate rows found"
            )
        elif found:
            duplicate_summary = f"{found} duplicate row(s) found and intentionally kept"
        else:
            duplicate_summary = "no duplicate rows found"
        fit_diagnosis_lines = [
            f"{row.get('name')}: {row.get('fit_diagnosis')}"
            for row in state.get("leaderboard", [])
            if row.get("fit_diagnosis") and "No overfitting or underfitting" not in row.get("fit_diagnosis", "")
        ]
        _schema = state.get("raw_schema") or {}
        _feats = state.get("feature_columns") or []
        _run_facts = {
            "numeric_features": sum(1 for c in _feats if (_schema.get(c) or {}).get("semantic_type") == "numeric"),
            "categorical_features": sum(
                1 for c in _feats if (_schema.get(c) or {}).get("semantic_type") in {"categorical", "bool", "text"}
            ),
            "missing_cells": int((state.get("dataset_profile") or {}).get("missing_cells", 0) or 0),
        }
        _lb = state.get("leaderboard", []) or []
        _scaled = [r.get("name") for r in _lb if r.get("scaling_applied")]
        _unscaled = [r.get("name") for r in _lb if r.get("name") and not r.get("scaling_applied")]
        _scaling_fact = state.get("scaling_method")
        if _scaled and _unscaled:
            _scaling_fact = (
                f"{state.get('scaling_method')} - applied ONLY to scale-sensitive models ({', '.join(_scaled)}); "
                f"NOT applied to {', '.join(_unscaled)}"
            )
        elif _lb and not _scaled:
            _scaling_fact = "none applied to any trained model"
        try:
            _diag = build_data_diagnostics(state)
            state["data_diagnostics"] = _diag
            _diag_notes = build_diagnostics_notes(state, _diag)
            state["leakage_report"] = build_leakage_report(state, _diag)
        except Exception as exc:
            _warn(state, f"Data diagnostics skipped: {exc}")
            # Never let a failure read as "no leakage / no limitations found".
            _diag_notes = [
                "Data diagnostics could NOT be computed for this run (" + str(exc)[:160] + "). The absence of a "
                "class-distribution, leakage or limitations section here means the checks did not run, not that "
                "nothing was found."
            ]
            state["leakage_report"] = {
                "status": "failed",
                "summary": "Leakage and limitation checks failed to run; no conclusion about leakage can be drawn from this report.",
                "findings": [], "limitations": [], "checks_run": [],
            }
        _cov = state.get("class_weight_coverage") or {}
        if _cov:
            _run_facts["class_weight_not_applied"] = _cov.get("not_applied") or []
        explanation_text, report_llm_meta = generate_pipeline_explanation(
            user_goal=state.get("user_goal", ""),
            preprocessing_plan=state.get("preprocessing_plan", []),
            feature_plan=state.get("feature_engineering_plan", []),
            reduction_plan=state.get("dimensionality_reduction_plan", []),
            best_model_name=best["name"],
            tuning_outcomes=[
                {
                    "name": r.get("name"),
                    "tuning_performed": bool(r.get("tuning_performed")),
                    "tuning_trials": r.get("tuning_trials", 0),
                    "tuning_skipped_reason": r.get("tuning_skipped_reason"),
                }
                for r in (state.get("leaderboard") or [])
            ] or None,
            decision_fields={
                "outlier_strategy": state.get("outlier_strategy"),
                "encoding_type": state.get("encoding_type"),
                "scaling_method": _scaling_fact,
                "imbalance_handling": (
                    f"{state.get('imbalance_handling')} (applied to: {', '.join(_cov.get('applied') or [])}; "
                    f"NOT applied to: {', '.join(_cov.get('not_applied') or []) or 'none'})"
                    if _cov else str(state.get("imbalance_handling"))
                ) + _oversample_skip_suffix(state),
                "duplicate_handling": duplicate_summary,
                "feature_selection": fsel.get("method") if fsel.get("enabled") else None,
                "polynomial_features": poly.get("enabled"),
                "hyperparameter_tuning": state.get("enable_hyperparameter_tuning"),
            },
            hard_corrections=state.get("hard_corrections", []),
            soft_flags=state.get("soft_flags", []),
            dataset_studio_flags=state.get("dataset_studio_reconciliation", []),
            goal_alignment_notes=state.get("goal_alignment_notes", []),
            fit_diagnosis_lines=fit_diagnosis_lines,
            run_facts=_run_facts,
            methodology_notes=build_methodology_notes(state),
            diagnostics_notes=_diag_notes,
        )
        state["pipeline_explanation"] = explanation_text
        # Surface the report-writing LLM's own cost/success accounting at the
        # top level of state, same pattern as supervisor_llm_*/training_llm_*
        # above — kept as its own set of fields (not merged into those) since
        # this LLM answers "was the explanation good", not "was the decision
        # good"; see the report_llm_* docstring in state.py.
        state["report_llm_attempted"] = report_llm_meta.get("attempted", False)
        state["report_llm_used"] = report_llm_meta.get("used", False)
        state["report_llm_latency_seconds"] = report_llm_meta.get("latency_seconds")
        state["report_llm_tokens_total"] = report_llm_meta.get("tokens_total")
        state["report_llm_error"] = report_llm_meta.get("error")
        state["report_llm_skipped"] = bool(report_llm_meta.get("skipped", False))
        if report_llm_meta.get("error") and report_llm_meta.get("attempted"):
            _warn(
                state,
                f"Report-writing LLM call failed; used the deterministic pipeline "
                f"explanation instead. Reason: {report_llm_meta.get('error')}",
            )
    except Exception as exc:
        # Hard fallback to the old goal-blind but always-correct summary —
        # a broken import or LLM outage should never take down this node.
        _warn(state, f"Could not generate goal-aware pipeline explanation: {exc}")
        state["pipeline_explanation"] = summarize_pipeline(
            state.get("preprocessing_plan", []),
            state.get("feature_engineering_plan", []),
            state.get("dimensionality_reduction_plan", []),
            best["name"],
        )
        state["report_llm_attempted"] = state.get("report_llm_attempted", False)
        state["report_llm_used"] = False
        state["report_llm_latency_seconds"] = state.get("report_llm_latency_seconds")
        state["report_llm_tokens_total"] = state.get("report_llm_tokens_total")
        state["report_llm_error"] = f"{type(exc).__name__}: {exc}"
    return state


def build_input_form_schema(feature_columns: List[str], feature_schema: Dict[str, str], defaults: Dict[str, Any]) -> List[Dict[str, Any]]:
    fields = []
    for col in feature_columns:
        semantic = feature_schema[col]
        ui_type = "text"
        if semantic == "numeric":
            ui_type = "number"
        elif semantic == "datetime":
            ui_type = "datetime"
        elif semantic == "bool":
            ui_type = "checkbox"
        elif semantic == "categorical":
            ui_type = "select"
        fields.append(
            {
                "name": col,
                "semantic_type": semantic,
                "ui_type": ui_type,
                "default": safe_jsonable(defaults.get(col)),
            }
        )
    return fields

PIPELINE_CONFIG_FIELDS = [
    "model_families", "metrics_plan", "metrics_rationale",
    "missing_value_strategy", "duplicate_handling",
    "duplicates_found", "duplicates_removed",
    "outlier_strategy", "encoding_type", "scaling_method",
    "normalization", "imbalance_handling", "feature_interactions",
    "polynomial_features", "feature_selection_plan",
    "cross_validation_strategy", "cv_folds",
    "enable_hyperparameter_tuning",
]

def build_pipeline_config_payload(source: Dict[str, Any]) -> Dict[str, Any]:
    """Single source of truth for the 'pipeline_config' shape sent to both
    the artifact metadata (save_pipeline_node) and the live API response
    (app.py). Add new fields here ONCE — both call sites pick it up."""
    defaults = {
        "model_families": [], "metrics_plan": [], "metrics_rationale": "",
        "missing_value_strategy": {}, "duplicate_handling": "",
        "duplicates_found": 0, "duplicates_removed": 0,
        "outlier_strategy": "", "encoding_type": "", "scaling_method": "",
        "normalization": False, "imbalance_handling": "",
        "feature_interactions": False, "polynomial_features": {},
        "feature_selection_plan": {}, "cross_validation_strategy": "",
        "cv_folds": None, "enable_hyperparameter_tuning": True,
    }
    return {k: source.get(k, defaults[k]) for k in PIPELINE_CONFIG_FIELDS}

def save_pipeline_node(state: AutoMLState) -> AutoMLState:
    _append_workflow(state, "save_pipeline")
    best = state.get("best_candidate")
    if not best:
        return state

    artifact_dir = Path(state["artifact_dir"])
    artifact_dir.mkdir(parents=True, exist_ok=True)

    bundle_path = artifact_dir / "best_pipeline.joblib"
    metadata_path = artifact_dir / "metadata.json"

    metadata = {
        "run_id": state["run_id"],
        "created_at": datetime.utcnow().isoformat() + "Z",
        "original_filename": state.get("original_filename"),
        "selected_task": state["selected_task"],
        "target_column": state.get("target_column"),
        "time_column": state.get("time_column"),
        "feature_columns": best["feature_columns"],
        "dropped_features": state.get("dropped_features", []),
        "feature_schema": best["feature_schema"],
        "training_defaults": best["training_defaults"],
        "supervisor_decision": state.get("supervisor_decision", {}),
        # Duplicated out of supervisor_decision at the top level for easy
        # frontend access — see decision_confidence in state.py for what
        # this is and how it differs from reliability_report below.
        "decision_confidence": state.get("decision_confidence", 0),
        "decision_confidence_reason": state.get("decision_confidence_reason", ""),
        "leaderboard": state.get("leaderboard", []),
        "best_model_name": best["name"],
        "best_metrics": best["metrics"],
        "best_hyperparameters": best.get("best_params", {}),
        "best_tuning_performed": best.get("tuning_performed", False),
        "best_tuning_trials": best.get("tuning_trials", 0),
        "best_tuning_cv_folds": best.get("tuning_cv_folds", 0),
        "pipeline_explanation": state.get("pipeline_explanation", ""),
        "decision_trace": state.get("decision_trace", []),
        "model_comparison_explanation": state.get("model_comparison_explanation", ""),
        "reliability_report": state.get("reliability_report", {}),
        "selected_models": state.get("selected_models", []),
        "model_recommendations": state.get("model_recommendations", []),
        "preprocessing_plan": state.get("preprocessing_plan", []),
        "feature_engineering_plan": state.get("feature_engineering_plan", []),
        "dimensionality_reduction_plan": state.get("dimensionality_reduction_plan", []),
        "dataset_studio_operations": state.get("dataset_studio_operations", []),
        "dataset_studio_ops_log": state.get("dataset_studio_ops_log", []),
        "dataset_studio_reconciliation": state.get("dataset_studio_reconciliation", []),
        # Fine-grained per-step config actually applied to every candidate this
        # run — surfaced so a per-model "how was this trained" detail view can
        # show the real settings instead of guessing from plan text.
        "pipeline_config": build_pipeline_config_payload(state),
        "input_form_schema": build_input_form_schema(best["feature_columns"], best["feature_schema"], best["training_defaults"]),
        "dataset_profile": state.get("dataset_profile", {}),
        "raw_schema": state.get("raw_schema", {}),
        "sample_rows": state.get("sample_rows", []),
        "workflow_path": state.get("workflow_path", []),
        "warnings": state.get("warnings", []),
        "errors": state.get("errors", []),
    }

    bundle = {
        "pipeline": best["pipeline"],
        "metadata": metadata,
    }

    joblib.dump(bundle, bundle_path)
    metadata_path.write_text(json.dumps(metadata, indent=2, default=safe_jsonable), encoding="utf-8")

    state["artifact_bundle_path"] = str(bundle_path)
    state["artifact_metadata_path"] = str(metadata_path)
    return state


def _timed_node(name: str, fn):
    """Wrap a graph node so its wall-clock seconds land in state["node_timings_seconds"][name].
    Measurement only: the node's inputs, outputs and exceptions pass through unchanged (a node that raises is
    not recorded, since the run is aborting anyway)."""
    def wrapper(state):
        t0 = time.perf_counter()
        result = fn(state)
        elapsed = round(time.perf_counter() - t0, 4)
        target = result if isinstance(result, dict) else state
        try:
            timings = dict(target.get("node_timings_seconds") or state.get("node_timings_seconds") or {})
            timings[name] = elapsed
            target["node_timings_seconds"] = timings
        except Exception:  # noqa: BLE001 - timing must never break a run
            pass
        return result
    wrapper.__name__ = getattr(fn, "__name__", name)
    return wrapper


def build_graph():
    graph = StateGraph(AutoMLState)
    _node = graph.add_node
    graph.add_node = lambda name, fn, *a, **k: _node(name, _timed_node(name, fn), *a, **k)

    graph.add_node("ingest_data", ingest_data_node)
    graph.add_node("validate_schema", validate_schema_node)
    graph.add_node("profile_data", profile_data_node)
    graph.add_node("infer_task_type", infer_task_type_node)
    graph.add_node("detect_target", detect_target_node)
    graph.add_node("choose_preprocessing", choose_preprocessing_node)
    graph.add_node("preprocess_data", preprocess_data_node)
    graph.add_node("choose_feature_engineering", choose_feature_engineering_node)
    graph.add_node("apply_feature_engineering", apply_feature_engineering_node)
    graph.add_node("choose_dimensionality_reduction", choose_dimensionality_reduction_node)
    graph.add_node("apply_dimensionality_reduction", apply_dimensionality_reduction_node)
    graph.add_node("choose_model_family", choose_model_family_node)
    graph.add_node("train_candidate_models", train_candidate_models_node)
    graph.add_node("evaluate_models", evaluate_models_node)
    graph.add_node("fallback_repair_node", fallback_repair_node)
    graph.add_node("compare_models", compare_models_node)
    graph.add_node("explain_pipeline", explain_pipeline_node)
    graph.add_node("save_pipeline", save_pipeline_node)

    graph.set_entry_point("ingest_data")
    graph.add_edge("ingest_data", "validate_schema")
    graph.add_edge("validate_schema", "profile_data")
    graph.add_edge("profile_data", "infer_task_type")
    graph.add_edge("infer_task_type", "detect_target")
    graph.add_edge("detect_target", "choose_preprocessing")
    graph.add_edge("choose_preprocessing", "preprocess_data")
    graph.add_edge("preprocess_data", "choose_feature_engineering")
    graph.add_edge("choose_feature_engineering", "apply_feature_engineering")
    graph.add_edge("apply_feature_engineering", "choose_dimensionality_reduction")
    graph.add_edge("choose_dimensionality_reduction", "apply_dimensionality_reduction")
    graph.add_edge("apply_dimensionality_reduction", "choose_model_family")
    graph.add_edge("choose_model_family", "train_candidate_models")
    graph.add_edge("train_candidate_models", "evaluate_models")
    graph.add_conditional_edges("evaluate_models", should_go_to_fallback)
    graph.add_edge("fallback_repair_node", "compare_models")
    graph.add_edge("compare_models", "explain_pipeline")
    graph.add_edge("explain_pipeline", "save_pipeline")
    graph.add_edge("save_pipeline", END)

    return graph.compile()


AUTOML_GRAPH = build_graph()


def execute_training_workflow(initial_state: AutoMLState) -> AutoMLState:
    result = AUTOML_GRAPH.invoke(initial_state)
    return result


def load_bundle(bundle_path: str) -> Dict[str, Any]:
    return joblib.load(bundle_path)


def predict_with_bundle(bundle: Dict[str, Any], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    pipeline = bundle["pipeline"]
    metadata = bundle["metadata"]
    aligned_df, warnings = align_input_dataframe(
        rows,
        metadata["feature_columns"],
        metadata["feature_schema"],
        metadata["training_defaults"],
    )

    task = metadata["selected_task"]

    if task in {"binary_classification", "multiclass_classification", "multilabel_classification", "regression", "multioutput_regression", "anomaly_detection", "clustering"}:
        predictions = pipeline.predict(aligned_df)
        output = np.asarray(predictions).tolist()
    elif task == "dimensionality_reduction":
        output = pipeline.transform(aligned_df).tolist()
    else:
        raise ValueError(f"Prediction for task '{task}' is not implemented in this core workflow.")

    return {
        "task": task,
        "predictions": output,
        "warnings": warnings,
        "aligned_columns": metadata["feature_columns"],
    }