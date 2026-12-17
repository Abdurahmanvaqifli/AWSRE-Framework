"""
AWSRE recommendation core (no Streamlit code).

host + watermark features -> ML prediction for every trained
(method, alpha) strategy -> weight-free Pareto filtering -> the
Pareto-optimal candidate closest to the normalized ideal (utopia) point.

This is the same selection rule as
experiments/train_performance_models.py:evaluate_recommendations, which
is how the framework was validated offline. Both pages/6_Intelligent_Mode.py
and the simple home page (pages/0_Home.py) call into this module, so they
always recommend the same strategy for the same input.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd


# ============================================================
# MODEL LOCATION
# These MUST match the model_metadata.json of the loaded models exactly,
# since the models were fit on data with these columns, in this order.
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_PRIMARY_RESULTS_DIR = PROJECT_ROOT / "experiments" / "scientific_results"
_BACKUP_RESULTS_DIR = PROJECT_ROOT / "experiments" / "scientific_results_v1_backup_3methods"

# The site uses the 6-method LightGBM models kept in the code repository
# (models/awsre_6method, ~30 MB; decision 2026-12-17, trained and evaluated
# by research/stronger_models/train_site_models.py). If that folder is
# missing, it falls back to the dissertation's 3-method models
# (Hugging Face repository below).
SIX_METHOD_RESULTS_DIR = PROJECT_ROOT / "models" / "awsre_6method"
THREE_METHOD_MODEL_REPO = "avaqifli/awsre-models"


def _has_models(folder: Path) -> bool:
    return (folder / "models" / "model_metadata.json").exists()


def _has_six_method_models() -> bool:
    return (SIX_METHOD_RESULTS_DIR / "model_metadata.json").exists()


def _resolve_results_dir() -> Path:
    """Use the first results directory that holds a trained
    model_metadata.json: a local full run, then the dissertation's 3-method
    models. No file is copied or moved."""
    for folder in (_PRIMARY_RESULTS_DIR, _BACKUP_RESULTS_DIR):
        if _has_models(folder):
            return folder
    return _PRIMARY_RESULTS_DIR


def _download_models_if_missing() -> None:
    """Without the in-repository 6-method models, fetch the 3-method models
    once from Hugging Face (they are too large for the code repository)."""
    if _has_six_method_models() or _has_models(_PRIMARY_RESULTS_DIR) or _has_models(_BACKUP_RESULTS_DIR):
        return
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=THREE_METHOD_MODEL_REPO,
        local_dir=str(_BACKUP_RESULTS_DIR / "models"),
    )


_download_models_if_missing()
USING_SIX_METHOD_MODELS = _has_six_method_models()
RESULTS_DIR = SIX_METHOD_RESULTS_DIR if USING_SIX_METHOD_MODELS else _resolve_results_dir()
USING_BACKUP_RESULTS = RESULTS_DIR == _BACKUP_RESULTS_DIR
MODEL_DIR = RESULTS_DIR if USING_SIX_METHOD_MODELS else RESULTS_DIR / "models"

CLEAN_QUALITY_MODEL_PATH = MODEL_DIR / "clean_quality_model.joblib"
STRATEGY_PERFORMANCE_MODEL_PATH = MODEL_DIR / "strategy_performance_model.joblib"

# The attack model may have been replaced with the smaller retrained
# version (see experiments/retrain_attack_model_compact.py). Try the
# original name first, then the compact name.
ATTACK_MODEL_CANDIDATES = [
    MODEL_DIR / "attack_recovery_model.joblib",
    MODEL_DIR / "attack_recovery_model_compact.joblib",
]

MODEL_METADATA_PATH = MODEL_DIR / "model_metadata.json"
# Written by research/five_method/train_five_method_models.py: test-set
# metrics of exactly these models (absent for the 3-method models).
MODEL_SUMMARY_PATH = MODEL_DIR / "model_summary.json"


# ============================================================
# FEATURE COLUMNS
# ============================================================

HOST_FEATURES = [
    "host_width", "host_height", "host_resolution", "host_aspect_ratio",
    "host_brightness", "host_contrast", "host_entropy", "host_edge_density",
    "host_texture_variance", "host_frequency_energy",
    "host_high_frequency_ratio", "host_dynamic_range", "host_noise_level",
    "host_gradient_complexity", "host_histogram_uniformity",
    "host_smooth_area_ratio", "host_image_complexity_score",
]

WATERMARK_FEATURES = [
    "watermark_density", "watermark_entropy", "watermark_edge_complexity",
    "watermark_connected_components", "watermark_compactness",
    "watermark_fill_ratio", "watermark_symmetry_score",
    "watermark_stroke_complexity", "watermark_structural_complexity",
    "watermark_complexity_score",
]

STRATEGY_FEATURES = ["alpha", "method"]
ATTACK_EXTRA_FEATURES = ["attack_parameter_numeric", "attack_type"]

CLEAN_MODEL_FEATURES = HOST_FEATURES + WATERMARK_FEATURES + STRATEGY_FEATURES
STRATEGY_MODEL_FEATURES = HOST_FEATURES + WATERMARK_FEATURES + STRATEGY_FEATURES
ATTACK_MODEL_FEATURES = HOST_FEATURES + WATERMARK_FEATURES + STRATEGY_FEATURES + ATTACK_EXTRA_FEATURES

# core/feature_extraction.py's HostFeatures/WatermarkFeatures dataclasses do
# NOT use the "host_"/"watermark_" prefixed names the trained models expect
# (those prefixes were added when the scientific dataset CSV was built).
# This maps each required model column to the dataclass field it comes from.
HOST_FEATURE_KEY_MAP = {
    "host_width": "width",
    "host_height": "height",
    "host_resolution": "resolution",
    "host_aspect_ratio": "aspect_ratio",
    "host_brightness": "brightness",
    "host_contrast": "contrast",
    "host_entropy": "entropy",
    "host_edge_density": "edge_density",
    "host_texture_variance": "texture_variance",
    "host_frequency_energy": "frequency_energy",
    "host_high_frequency_ratio": "high_frequency_ratio",
    "host_dynamic_range": "dynamic_range",
    "host_noise_level": "noise_level",
    "host_gradient_complexity": "gradient_complexity",
    "host_histogram_uniformity": "histogram_uniformity",
    "host_smooth_area_ratio": "smooth_area_ratio",
    "host_image_complexity_score": "image_complexity_score",
}

WATERMARK_FEATURE_KEY_MAP = {
    "watermark_density": "density",
    "watermark_entropy": "entropy",
    "watermark_edge_complexity": "edge_complexity",
    "watermark_connected_components": "connected_components",
    "watermark_compactness": "compactness",
    "watermark_fill_ratio": "fill_ratio",
    "watermark_symmetry_score": "symmetry_score",
    "watermark_stroke_complexity": "stroke_complexity",
    "watermark_structural_complexity": "structural_complexity",
    # this one is already stored under its full prefixed name in the dataclass
    "watermark_complexity_score": "watermark_complexity_score",
}

# The scientific data collection always resized watermarks to this size
# (experiments/scientific_config.py: REQUESTED_WATERMARK_SIZE = 32) before
# extracting features, so the same size must be used here.
WATERMARK_FEATURE_SIZE = (32, 32)


# ============================================================
# TRAINED (method, alpha) DOMAIN
# Read live from model_metadata.json so new methods/alphas are picked up
# automatically after retraining.
# ============================================================

_DEFAULT_TRAINED_METHODS = ["DCT", "DWT", "DCT-SVD"]
_DEFAULT_TRAINED_ALPHAS = [10.0, 15.0, 20.0, 25.0, 30.0]


def load_trained_domain(metadata_path: Path) -> Tuple[List[str], List[float]]:
    """Read the trained (method, alpha) domain from model_metadata.json."""
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        methods = [str(m) for m in metadata.get("methods", [])]
        alphas = [float(a) for a in metadata.get("alpha_domain", [])]

        if methods and alphas:
            return methods, alphas
    except (OSError, ValueError, json.JSONDecodeError):
        pass

    return list(_DEFAULT_TRAINED_METHODS), list(_DEFAULT_TRAINED_ALPHAS)


TRAINED_METHODS, TRAINED_ALPHAS = load_trained_domain(MODEL_METADATA_PATH)


def load_model_summary() -> Optional[dict]:
    """Test-set results of the loaded models (model_summary.json), or None
    for the dissertation's 3-method models, which have no such file (their
    numbers are in research_results.py)."""
    try:
        return json.loads(MODEL_SUMMARY_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


MODEL_SUMMARY = load_model_summary()


# ============================================================
# WHICH METHODS FIT THIS PHOTO
# Some methods have less room than others: DWT-SVD embeds into the
# half-size wavelet band, so it needs photos of about 512 px or more for
# the 32x32 mark. A strategy that cannot embed the mark into this photo
# is not offered (no prediction is shown for it).
# ============================================================

_FEASIBLE_CACHE: Dict[Tuple[int, int, str], bool] = {}


def method_fits(method: str, height: int, width: int) -> bool:
    cache_key = (int(height), int(width), method)
    if cache_key not in _FEASIBLE_CACHE:
        from watermarking.registry import create_watermarker

        needed_h, needed_w = WATERMARK_FEATURE_SIZE
        try:
            algorithm = create_watermarker(method)
            if hasattr(algorithm, "maximum_watermark_shape"):
                capacity = algorithm.maximum_watermark_shape(np.zeros((int(height), int(width)), dtype=np.uint8))
            else:
                capacity = (int(height) // 8, int(width) // 8)
            fits = int(capacity[0]) >= needed_h and int(capacity[1]) >= needed_w
        except Exception:
            fits = False
        _FEASIBLE_CACHE[cache_key] = fits
    return _FEASIBLE_CACHE[cache_key]


def feasible_methods(height: int, width: int, methods: Optional[List[str]] = None) -> List[str]:
    return [m for m in (methods or TRAINED_METHODS) if method_fits(m, height, width)]


# ============================================================
# MODEL LOADING (callers cache the result, e.g. st.cache_resource)
# ============================================================

def load_models(include_attack_model: bool = True):
    """Return (clean_model, strategy_model, attack_model,
    attack_model_path_used, errors).

    The forests are large; pages that never simulate a single attack (the
    home page) pass include_attack_model=False to skip the attack model and
    save several hundred MB of RAM.
    """
    errors = []

    clean_model = None
    strategy_model = None
    attack_model = None
    attack_model_path_used = None

    if CLEAN_QUALITY_MODEL_PATH.exists():
        clean_model = joblib.load(CLEAN_QUALITY_MODEL_PATH)
    else:
        errors.append(f"Missing: {CLEAN_QUALITY_MODEL_PATH}")

    if STRATEGY_PERFORMANCE_MODEL_PATH.exists():
        strategy_model = joblib.load(STRATEGY_PERFORMANCE_MODEL_PATH)
    else:
        errors.append(f"Missing: {STRATEGY_PERFORMANCE_MODEL_PATH}")

    for candidate in ATTACK_MODEL_CANDIDATES if include_attack_model else []:
        if candidate.exists():
            attack_model = joblib.load(candidate)
            attack_model_path_used = candidate
            break

    return clean_model, strategy_model, attack_model, attack_model_path_used, errors


# ============================================================
# CANDIDATE FRAME
# ============================================================

def build_candidate_frame(
    host_row: Dict[str, float],
    watermark_row: Dict[str, float],
    methods: List[str],
    alphas: List[float],
) -> pd.DataFrame:
    rows = []
    for method in methods:
        for alpha in alphas:
            row = {}
            for feature in HOST_FEATURES:
                row[feature] = host_row[HOST_FEATURE_KEY_MAP[feature]]
            for feature in WATERMARK_FEATURES:
                row[feature] = watermark_row[WATERMARK_FEATURE_KEY_MAP[feature]]
            row["alpha"] = float(alpha)
            row["method"] = method
            rows.append(row)
    return pd.DataFrame(rows)


# ============================================================
# PARETO SELECTION
# Mirrors experiments/train_performance_models.py:pareto_mask /
# evaluate_recommendations.
# ============================================================

def pareto_mask(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    count = len(values)
    keep = np.ones(count, dtype=bool)

    for i in range(count):
        dominated = (
            np.all(values <= values[i], axis=1)
            & np.any(values < values[i], axis=1)
        )
        dominated[i] = False
        if np.any(dominated):
            keep[i] = False

    return keep


def estimate_correlation_from_ber(
    predicted_ber: float, watermark_density: float, n_bits: int
) -> float:
    """Analytic estimate of watermarking.metrics.calculate_correlation()'s
    cosine-similarity score, derived from a predicted BER -- NOT a
    separately trained regression model (the strategy-performance model
    only predicts clean_mse / mean_attack_ber / embedding_time).

    Assumes the predicted BER acts like an i.i.d. bit-flip channel at rate
    e on the binary watermark (n_bits bits, n1 = density * n_bits ones):
        dot(w, w')  = n1 * (1 - e)
        ones(w')    = n1 * (1 - e) + (n_bits - n1) * e
        correlation = dot(w, w') / sqrt(n1 * ones(w'))
    Real attacks are not i.i.d. bit flips, so treat this as indicative.
    """
    e = float(np.clip(predicted_ber, 0.0, 1.0))
    n1 = float(watermark_density) * float(n_bits)
    if n1 <= 0.0 or n1 >= n_bits:
        return float("nan")

    dot = n1 * (1.0 - e)
    ones_after = n1 * (1.0 - e) + (n_bits - n1) * e
    denominator = np.sqrt(n1 * ones_after)
    if denominator <= 0:
        return float("nan")
    return float(np.clip(dot / denominator, 0.0, 1.0))


def normalized_weights(weights: Sequence[float], n_objectives: int) -> np.ndarray:
    """Priority vector w with w_k >= 0 and sum w_k = 1 (dissertation 3.3)."""
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (n_objectives,) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError(f"Need {n_objectives} non-negative weights, not all zero.")
    return weights / weights.sum()


def select_by_priority(objectives: np.ndarray, weights: Sequence[float]):
    """Dissertation eq. (3.3.4), user-priority mode:
        s_rec(w) = argmin_s  sum_k w_k * v~_k(s)
    with the predicted objectives min-max normalized over ALL candidate
    strategies. With every w_k > 0 the winner is always Pareto-optimal.
    Returns (winner row index, Pareto mask, winner's weighted sum)."""
    mask = pareto_mask(objectives)
    minimum = np.min(objectives, axis=0)
    span = np.max(objectives, axis=0) - minimum
    span[span == 0] = 1.0
    normalized = (objectives - minimum) / span
    scores = normalized @ normalized_weights(weights, objectives.shape[1])
    # Ties (possible when a weight is 0) go to a Pareto-optimal strategy.
    order = np.lexsort((~mask, scores))
    winner = int(order[0])
    return winner, mask, float(scores[winner])


def select_utopia_candidate(objectives: np.ndarray, weights: Optional[Sequence[float]] = None):
    """
    objectives: (n_candidates, n_objectives), all MINIMIZED.
    weights:    None -> dissertation eq. (3.3.3): the Pareto-optimal
                strategy closest to the utopia point (min-max normalized
                over the Pareto set, Euclidean). Given -> eq. (3.3.4), see
                select_by_priority().
    Returns (winner row index, Pareto mask, winner's distance / score).
    """
    if weights is not None:
        return select_by_priority(objectives, weights)
    mask = pareto_mask(objectives)
    pareto_indexes = np.where(mask)[0]

    candidate = objectives[pareto_indexes]
    minimum = np.min(candidate, axis=0)
    maximum = np.max(candidate, axis=0)
    denominator = maximum - minimum
    denominator[denominator == 0] = 1.0

    normalized = (candidate - minimum) / denominator
    distance = np.linalg.norm(normalized, axis=1)

    best_local = int(np.argmin(distance))
    return int(pareto_indexes[best_local]), mask, float(distance[best_local])


# ============================================================
# ONE-CALL RECOMMENDATION
# ============================================================

OBJECTIVE_COLUMNS = ["pred_clean_mse", "pred_mean_attack_ber", "pred_embedding_time_seconds"]


@dataclass
class Recommendation:
    candidates: pd.DataFrame
    winner_index: int
    pareto_flags: np.ndarray
    utopia_distance: float

    @property
    def winner(self) -> pd.Series:
        return self.candidates.iloc[self.winner_index]


def predict_candidates(
    host_row: Dict[str, float],
    watermark_row: Dict[str, float],
    clean_model,
    strategy_model,
    methods: Optional[List[str]] = None,
    alphas: Optional[List[float]] = None,
) -> pd.DataFrame:
    """Predicted clean quality, robustness and time for every strategy
    that can embed the mark into this photo."""
    usable = feasible_methods(int(host_row["height"]), int(host_row["width"]), methods)
    if not usable:
        raise ValueError("No trained method can embed the 32x32 mark into this photo.")
    candidates = build_candidate_frame(
        host_row,
        watermark_row,
        usable,
        alphas or TRAINED_ALPHAS,
    )

    clean_predictions = clean_model.predict(candidates[CLEAN_MODEL_FEATURES])
    strategy_predictions = strategy_model.predict(candidates[STRATEGY_MODEL_FEATURES])

    candidates["pred_clean_psnr"] = clean_predictions[:, 0]
    candidates["pred_clean_ssim"] = clean_predictions[:, 1]
    candidates["pred_clean_mse"] = strategy_predictions[:, 0]
    candidates["pred_mean_attack_ber"] = strategy_predictions[:, 1]
    candidates["pred_embedding_time_seconds"] = strategy_predictions[:, 2]

    n_bits = int(WATERMARK_FEATURE_SIZE[0] * WATERMARK_FEATURE_SIZE[1])
    density = float(watermark_row["density"])
    candidates["pred_mean_attack_corr"] = candidates["pred_mean_attack_ber"].apply(
        lambda ber: estimate_correlation_from_ber(ber, density, n_bits)
    )
    return candidates


def predict_attack_outcomes(
    candidate: pd.Series,
    attack_model,
    attacks: List[Tuple[str, float]],
) -> pd.DataFrame:
    """attack_recovery_model's predicted BER and correlation for one
    candidate strategy under each (attack, parameter). Like every other
    prediction here, nothing is embedded or attacked."""
    rows = []
    for attack, parameter in attacks:
        row = {feature: candidate[feature] for feature in HOST_FEATURES + WATERMARK_FEATURES}
        row["alpha"] = float(candidate["alpha"])
        row["method"] = str(candidate["method"])
        row["attack_type"] = attack
        row["attack_parameter_numeric"] = float(parameter)
        rows.append(row)

    frame = pd.DataFrame(rows)[ATTACK_MODEL_FEATURES]
    predictions = np.asarray(attack_model.predict(frame))

    return pd.DataFrame({
        "attack": [attack for attack, _ in attacks],
        "parameter": [float(parameter) for _, parameter in attacks],
        "pred_ber": np.clip(predictions[:, 0], 0.0, 1.0),
        "pred_corr": np.clip(predictions[:, 1], 0.0, 1.0),
    })


def recommend(
    host_row: Dict[str, float],
    watermark_row: Dict[str, float],
    clean_model,
    strategy_model,
    weights: Optional[Sequence[float]] = None,
) -> Recommendation:
    """Predict every candidate and pick the winner: Pareto + ideal point
    (eq. 3.3.3) without a priority, weighted sum (eq. 3.3.4) with one.
    weights: priority of (MSE, BER, time), i.e. of OBJECTIVE_COLUMNS."""
    candidates = predict_candidates(host_row, watermark_row, clean_model, strategy_model)
    objectives = candidates[OBJECTIVE_COLUMNS].to_numpy(dtype=float)
    winner_index, pareto_flags, distance = select_utopia_candidate(objectives, weights)
    candidates["pareto_optimal"] = pareto_flags
    return Recommendation(candidates, winner_index, pareto_flags, distance)
