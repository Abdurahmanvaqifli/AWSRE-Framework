"""
AWSRE attack lab, visual checks and reproducibility helpers (no Streamlit).

Everything here MEASURES on the user's photo; nothing is predicted:

    embed_luma()          embed one (method, alpha) into the luminance channel
    run_attack()          one attack at any strength -> extracted mark, BER,
                          found / not found (same threshold as Verify)
    attack_sweep()        every lab attack over a fixed grid of strengths
    wrong_key_ber()       extract with a different key: shows the key matters
    wpsnr()               NVF-weighted PSNR (texture-masked invisibility)
    difference_map()      amplified |protected - original| as a heat map
    comparison_frame()    original | protected split at a slider position
    run_fingerprint()     everything needed to repeat a result exactly

Random attacks (Gaussian noise, salt & pepper) use a fixed seed (2026, the
same one core/protect.py uses), so a result repeats bit for bit.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.protect import (
    DEFAULT_KEY,
    FOUND_BER_THRESHOLD,
    _as_rgb,
    _binary,
    _merge_luma,
    _split_luma,
    scramble,
)
from watermarking.metrics import calculate_ber, calculate_psnr
from watermarking.registry import create_watermarker

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ATTACK_SEED = 2026


# ============================================================
# ATTACKS OFFERED IN THE LAB
# ============================================================

@dataclass(frozen=True)
class LabAttack:
    key: str            # name passed to attacks.pipeline (or "scale", handled here)
    minimum: float
    maximum: float
    step: float
    default: float
    sweep: Tuple[float, ...]   # strengths used by the "all attacks" table


LAB_ATTACKS: List[LabAttack] = [
    LabAttack("jpeg", 10, 100, 5, 70, (90, 70, 50, 30)),
    LabAttack("gaussian_noise", 0.0, 0.05, 0.005, 0.01, (0.005, 0.01, 0.02, 0.04)),
    LabAttack("salt_pepper", 0.0, 0.10, 0.005, 0.01, (0.005, 0.01, 0.03)),
    LabAttack("gaussian_blur", 1, 15, 2, 3, (3, 5, 7)),
    LabAttack("scale", 0.25, 1.0, 0.05, 0.5, (0.75, 0.5, 0.25)),
    LabAttack("crop", 0.5, 1.0, 0.01, 0.9, (0.95, 0.90, 0.75)),
    LabAttack("rotation", -15.0, 15.0, 0.5, 2.0, (1.0, 2.0, 5.0)),
    LabAttack("brightness", -60.0, 60.0, 5.0, 20.0, (-40.0, -20.0, 20.0, 40.0)),
    LabAttack("contrast", -60.0, 60.0, 5.0, 20.0, (-40.0, -20.0, 20.0, 40.0)),
    LabAttack("gamma", 0.5, 2.0, 0.05, 1.2, (0.7, 1.3)),
    LabAttack("sharpen", 0.0, 3.0, 0.25, 1.0, (0.5, 1.0, 2.0)),
]
LAB_ATTACKS_BY_KEY = {a.key: a for a in LAB_ATTACKS}


def apply_lab_attack(luma: np.ndarray, attack: str, parameter: float) -> np.ndarray:
    """Attack a grey image. "scale" = shrink by `parameter`, then enlarge back
    to the original size (what happens when a site resizes a photo and the
    copy is enlarged again before checking)."""
    if attack == "scale":
        factor = float(parameter)
        height, width = luma.shape[:2]
        if factor >= 1.0:
            return luma.copy()
        small = cv2.resize(
            luma,
            (max(1, int(round(width * factor))), max(1, int(round(height * factor)))),
            interpolation=cv2.INTER_AREA,
        )
        return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)

    from attacks.pipeline import apply_attack_array

    options = {"seed": ATTACK_SEED} if attack in ("gaussian_noise", "salt_pepper") else {}
    if attack == "gaussian_blur":
        parameter = int(parameter) | 1   # kernel size must be odd
    return np.asarray(apply_attack_array(luma, attack, parameter, **options), dtype=np.uint8)


# ============================================================
# EMBED ONCE, ATTACK MANY TIMES
# ============================================================

@dataclass
class Embedded:
    method: str
    alpha: float
    key: int
    luma: np.ndarray
    marked_luma: np.ndarray
    bits: np.ndarray          # scrambled bits that were embedded
    protected_rgb: np.ndarray


def embed_luma(photo: np.ndarray, mark: np.ndarray, method: str, alpha: float, key: int = DEFAULT_KEY) -> Embedded:
    rgb = _as_rgb(photo)
    bits = scramble(mark, key)
    luma, ycrcb = _split_luma(rgb)
    algorithm = create_watermarker(method, alpha=float(alpha))
    marked = np.asarray(algorithm.embed(luma, bits).watermarked_image, dtype=np.uint8)
    return Embedded(method, float(alpha), int(key), luma, marked, bits, _merge_luma(marked, ycrcb))


def _extract(embedded: Embedded, suspect_luma: np.ndarray) -> np.ndarray:
    algorithm = create_watermarker(embedded.method, alpha=embedded.alpha)
    return _binary(algorithm.extract(embedded.luma, suspect_luma, embedded.bits.shape).extracted_watermark)


@dataclass
class LabOutcome:
    attack: str
    parameter: float
    ber: float
    found: bool
    psnr_attacked: float          # attacked copy vs protected copy (how hard the attack was)
    extracted_mark: np.ndarray    # unscrambled, comparable with the logo
    attacked_luma: np.ndarray = field(repr=False, default=None)


def run_attack(embedded: Embedded, attack: str, parameter: float) -> LabOutcome:
    attacked = apply_lab_attack(embedded.marked_luma, attack, parameter)
    extracted = _extract(embedded, attacked)
    ber = float(calculate_ber(embedded.bits, extracted))
    try:
        psnr_attacked = float(calculate_psnr(embedded.marked_luma, attacked))
    except Exception:   # identical images -> infinite PSNR
        psnr_attacked = float("inf")
    return LabOutcome(
        attack=attack,
        parameter=float(parameter),
        ber=ber,
        found=ber <= FOUND_BER_THRESHOLD,
        psnr_attacked=psnr_attacked,
        extracted_mark=scramble(extracted, embedded.key),
        attacked_luma=attacked,
    )


def attack_sweep(embedded: Embedded) -> List[LabOutcome]:
    """Every lab attack at its sweep strengths (the "all attacks" table)."""
    outcomes = []
    for attack in LAB_ATTACKS:
        for parameter in attack.sweep:
            outcome = run_attack(embedded, attack.key, parameter)
            outcome.attacked_luma = None   # keep session memory small
            outcomes.append(outcome)
    return outcomes


def wrong_key_ber(embedded: Embedded, wrong_key: Optional[int] = None) -> float:
    """BER when the right copy is read with a different key: ~50 % means the
    key is needed to read the mark (chance level)."""
    wrong_key = embedded.key + 1 if wrong_key is None else int(wrong_key)
    extracted = _extract(embedded, embedded.marked_luma)
    # The extractor returns the embedded (scrambled) bits; unscrambling with
    # the wrong key and comparing with the true mark gives the wrong-key BER.
    true_mark = scramble(embedded.bits, embedded.key)
    return float(calculate_ber(true_mark, scramble(extracted, wrong_key)))


# ============================================================
# VISUAL CHECKS
# ============================================================

# Voloshynovskiy et al. (1999) noise visibility function, as used for
# WPSNR in the Checkmark benchmark: NVF = 1 / (1 + theta * local variance),
# theta = D / max local variance, D = 75 (Checkmark's default range 50..100).
WPSNR_D = 75.0
WPSNR_WINDOW = 3


def wpsnr(original: np.ndarray, marked: np.ndarray) -> float:
    original = np.asarray(original, dtype=np.float64)
    marked = np.asarray(marked, dtype=np.float64)
    mean = cv2.blur(original, (WPSNR_WINDOW, WPSNR_WINDOW))
    variance = np.maximum(cv2.blur(original * original, (WPSNR_WINDOW, WPSNR_WINDOW)) - mean * mean, 0.0)
    max_variance = float(variance.max())
    theta = WPSNR_D / max_variance if max_variance > 0 else 0.0
    nvf = 1.0 / (1.0 + theta * variance)
    weighted_mse = float(np.mean((nvf * (original - marked)) ** 2))
    if weighted_mse == 0:
        return float("inf")
    return float(10.0 * np.log10(255.0 ** 2 / weighted_mse))


def difference_map(original_luma: np.ndarray, marked_luma: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Heat map of |marked - original|. Returns (RGB map, gain, max diff).
    The gain stretches the largest difference to full brightness, so even
    tiny changes become visible; the caption must state the gain."""
    difference = np.abs(marked_luma.astype(np.int16) - original_luma.astype(np.int16)).astype(np.float32)
    largest = float(difference.max())
    gain = 255.0 / largest if largest > 0 else 1.0
    scaled = np.clip(difference * gain, 0, 255).astype(np.uint8)
    coloured = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(coloured, cv2.COLOR_BGR2RGB), gain, largest


def comparison_frame(original: np.ndarray, protected: np.ndarray, position: float) -> np.ndarray:
    """Original on the left of `position` (0..1), protected on the right,
    with a thin white divider."""
    original = _as_rgb(original)
    protected = _as_rgb(protected)
    width = original.shape[1]
    cut = int(round(np.clip(position, 0.0, 1.0) * width))
    frame = protected.copy()
    frame[:, :cut] = original[:, :cut]
    line = max(1, width // 300)
    frame[:, max(0, cut - line):min(width, cut + line)] = 255
    return frame


# ============================================================
# SESSION ID AND REPRODUCIBILITY
# ============================================================

def new_session_id(now: Optional[datetime] = None) -> str:
    now = now or datetime.now(timezone.utc)
    return f"AWSRE-{now:%Y%m%d}-{uuid.uuid4().hex[:6].upper()}"


def sha256_of_array(array: np.ndarray) -> str:
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def code_version() -> str:
    """Git commit of the running code (Streamlit Cloud deploys a git
    checkout); "unknown" when git is not available."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def model_version(metadata_path: Optional[Path] = None) -> str:
    """Short hash of model_metadata.json, so a report names the exact models."""
    if metadata_path is None:
        from core.recommender import MODEL_METADATA_PATH as metadata_path
    try:
        return hashlib.sha256(Path(metadata_path).read_bytes()).hexdigest()[:12]
    except Exception:
        return "unknown"


def run_fingerprint(photo: np.ndarray, mark: np.ndarray, method: str, alpha: float,
                    key: int = DEFAULT_KEY) -> Dict[str, object]:
    import numpy
    import sklearn

    return {
        "image_sha256": sha256_of_array(_as_rgb(photo)),
        "image_size": f"{photo.shape[1]}x{photo.shape[0]}",
        "mark_sha256": sha256_of_array(np.asarray(mark, dtype=np.uint8)),
        "method": method,
        "alpha": float(alpha),
        "key": int(key),
        "attack_seed": ATTACK_SEED,
        "found_ber_threshold": FOUND_BER_THRESHOLD,
        "code_version": code_version(),
        "model_version": model_version(),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scikit_learn": sklearn.__version__,
    }


def fingerprint_json(fingerprint: Dict[str, object]) -> str:
    return json.dumps(fingerprint, ensure_ascii=False, indent=2)
