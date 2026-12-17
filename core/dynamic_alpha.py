"""
Dynamic alpha update by attack regime (dissertation 3.2.6, results in 4.5.6),
run on the user's photo (no Streamlit).

Follows the dissertation's notebook "I_yenilik_dinamik_guclu_hucumlar"
(second protocol, Block-SVD, strong attack pool), with one difference: there
the numbers come from 200 images (train / test halves, 60 runs); here they
come from this one photo. Everything below is measured on the photo; nothing
is predicted.

Attack pool (K = 8):
    JPEG 40, JPEG 70, Gaussian noise variance 0.001 and 0.005 (on the 0-1
    scale), salt & pepper 0.01, Gaussian filter sigma 1.5, median 3x3,
    7x7 Gaussian blur.

Per-attack utility (the notebook's formula, z min-max over the tested alphas):
    u_j(alpha) = w_P z_PSNR + w_S z_SSIM + (w_B + w_C) (1 - z_BER,j)

Dynamic rule, eq. (3.2.6):
    alpha_dyn(lambda) = argmax_alpha  sum_j lambda_j u_j(alpha)

Online profile update, eq. (3.2.7), with a Gaussian likelihood of the observed
BER b_t (mu, sigma per attack and alpha; sigma >= 0.03):
    r_t,j ∝ lambda_t-1,j N(b_t; mu_j(alpha_t), sigma_j(alpha_t))
    lambda_t = (1 - eta) lambda_t-1 + eta r_t,   eta = 0.05, lambda_j >= 1e-3
Regime change detection: two-sided CUSUM on the standardised residual
(kappa = 0.5, h = 5); the "alarm only" variant re-estimates lambda by EM on
the last 40 observations after an alarm.

Four regimes of 200 steps each (the notebook's profiles):
    R1 mixed (uniform), R2 JPEG dominant (JPEG 40: 0.40, JPEG 70: 0.30),
    R3 strong noise (variance 0.005: 0.30, salt & pepper: 0.30,
    variance 0.001: 0.15), R4 filtering (Gaussian filter, median, blur 0.25
    each); the rest of the probability is split equally.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.domain_priority import DOMAIN_ALPHAS, DOMAIN_METHOD, DomainContext
from core.lab import ATTACK_SEED, _extract, apply_lab_attack, embed_luma
from core.protect import DEFAULT_KEY
from watermarking.metrics import calculate_ber, calculate_psnr, calculate_ssim


@dataclass(frozen=True)
class PoolAttack:
    key: str
    name_en: str
    name_az: str


POOL: Tuple[PoolAttack, ...] = (
    PoolAttack("jpeg_q40", "JPEG 40", "JPEG 40"),
    PoolAttack("jpeg_q70", "JPEG 70", "JPEG 70"),
    PoolAttack("gv_0.001", "Gaussian noise, var 0.001", "Qauss küyü, var 0,001"),
    PoolAttack("gv_0.005", "Gaussian noise, var 0.005", "Qauss küyü, var 0,005"),
    PoolAttack("sp_0.01", "Salt & pepper 0.01", "Duz-istiot 0,01"),
    PoolAttack("gf_1.5", "Gaussian filter σ 1.5", "Qauss süzgəci σ 1,5"),
    PoolAttack("median_3", "Median 3×3", "Median 3×3"),
    PoolAttack("blur_7x7", "Blur 7×7", "Bulanıqlıq 7×7"),
)
K = len(POOL)


def apply_pool_attack(luma: np.ndarray, key: str) -> np.ndarray:
    """One attack of the strong pool on a grey uint8 image."""
    if key == "jpeg_q40":
        return apply_lab_attack(luma, "jpeg", 40)
    if key == "jpeg_q70":
        return apply_lab_attack(luma, "jpeg", 70)
    if key in ("gv_0.001", "gv_0.005"):
        # variance on the 0-1 scale -> standard deviation relative to 255
        return apply_lab_attack(luma, "gaussian_noise", float(np.sqrt(float(key.split("_")[1]))))
    if key == "sp_0.01":
        return apply_lab_attack(luma, "salt_pepper", 0.01)
    if key == "gf_1.5":
        return cv2.GaussianBlur(luma, (0, 0), sigmaX=1.5, sigmaY=1.5)
    if key == "median_3":
        return cv2.medianBlur(luma, 3)
    if key == "blur_7x7":
        return apply_lab_attack(luma, "gaussian_blur", 7)
    raise ValueError(f"Unknown pool attack: {key}")


def _profile(main: Dict[int, float]) -> np.ndarray:
    profile = np.zeros(K)
    others = [i for i in range(K) if i not in main]
    rest = 1.0 - sum(main.values())
    for i, weight in main.items():
        profile[i] = weight
    for i in others:
        profile[i] = rest / len(others)
    return profile


@dataclass(frozen=True)
class Regime:
    key: str
    name_en: str
    name_az: str
    profile: Tuple[float, ...]


REGIMES: Tuple[Regime, ...] = (
    Regime("R1", "R1 mixed", "R1 qarışıq", tuple(np.ones(K) / K)),
    Regime("R2", "R2 JPEG dominant", "R2 JPEG üstün", tuple(_profile({0: 0.40, 1: 0.30}))),
    Regime("R3", "R3 strong noise", "R3 güclü küy", tuple(_profile({3: 0.30, 4: 0.30, 2: 0.15}))),
    Regime("R4", "R4 filtering", "R4 süzgəcləmə", tuple(_profile({5: 0.25, 6: 0.25, 7: 0.25}))),
)
REGIMES_BY_KEY = {r.key: r for r in REGIMES}

FIXED_ALPHA = 15.0       # universal fixed alpha of 4.5.4 (chosen in every split)
ETA = 0.05
LAMBDA_FLOOR = 1e-3
SIGMA_FLOOR = 0.03
CUSUM_KAPPA = 0.5
CUSUM_H = 5.0
EM_WINDOW = 40
EM_MIN = 15
STEPS_PER_REGIME = 200


# ============================================================
# MEASUREMENT
# ============================================================

@dataclass
class PoolMeasurement:
    alphas: Tuple[float, ...]
    psnr: np.ndarray        # (A,)
    ssim: np.ndarray        # (A,)
    ber: np.ndarray         # (K, A)


def measure_pool(
    photo: np.ndarray,
    mark: np.ndarray,
    alphas: Sequence[float] = DOMAIN_ALPHAS,
    method: str = DOMAIN_METHOD,
    key: int = DEFAULT_KEY,
    progress: Optional[Callable[[float], None]] = None,
) -> PoolMeasurement:
    """Embed every alpha, apply the 8 pool attacks, measure BER (and clean PSNR / SSIM)."""
    psnr, ssim = np.zeros(len(alphas)), np.zeros(len(alphas))
    ber = np.zeros((K, len(alphas)))
    for a, alpha in enumerate(alphas):
        embedded = embed_luma(photo, mark, method, float(alpha), key)
        psnr[a] = float(calculate_psnr(embedded.luma, embedded.marked_luma))
        ssim[a] = float(calculate_ssim(embedded.luma, embedded.marked_luma))
        for k, attack in enumerate(POOL):
            attacked = apply_pool_attack(embedded.marked_luma, attack.key)
            ber[k, a] = float(calculate_ber(embedded.bits, _extract(embedded, attacked)))
        if progress:
            progress((a + 1) / len(alphas))
    return PoolMeasurement(tuple(float(a) for a in alphas), psnr, ssim, ber)


def _minmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    low = values.min(axis=axis, keepdims=True)
    high = values.max(axis=axis, keepdims=True)
    span = high - low
    return (values - low) / np.where(span > 1e-12, span, 1.0)


def per_attack_utility(measurement: PoolMeasurement, context: DomainContext) -> np.ndarray:
    """u_j(alpha) for every pool attack j, shape (K, A)."""
    w_p, w_s, w_b, w_c = context.weights
    z_psnr = _minmax(measurement.psnr)
    z_ssim = _minmax(measurement.ssim)
    z_ber = _minmax(measurement.ber, axis=1)
    return w_p * z_psnr[None, :] + w_s * z_ssim[None, :] + (w_b + w_c) * (1.0 - z_ber)


def alpha_dyn_index(utility: np.ndarray, profile: Sequence[float]) -> int:
    """Eq. (3.2.6); ties go to the smaller alpha."""
    return int(np.argmax(np.asarray(profile) @ utility))


# ============================================================
# REGIME TABLE (known profile)
# ============================================================

@dataclass
class RegimeRow:
    regime: Regime
    alpha_dyn: float
    loss_fixed: float
    loss_static: float
    loss_dynamic: float


def regime_table(utility: np.ndarray, alphas: Sequence[float]) -> Tuple[float, List[RegimeRow]]:
    """Expected loss from the ideal per-attack choice when the regime's profile
    is known. Static = alpha_dyn of the uniform profile (the notebook's static
    rule); fixed = alpha 15."""
    alphas = list(alphas)
    oracle = utility.max(axis=1)                    # (K,)
    static = alpha_dyn_index(utility, np.ones(K) / K)
    fixed = alphas.index(FIXED_ALPHA)
    rows = []
    for regime in REGIMES:
        lam = np.asarray(regime.profile)
        dynamic = alpha_dyn_index(utility, lam)

        def loss(index: int) -> float:
            return float(lam @ (oracle - utility[:, index]))

        rows.append(RegimeRow(regime, alphas[dynamic], loss(fixed), loss(static), loss(dynamic)))
    return alphas[static], rows


# ============================================================
# ONLINE SIMULATION (eq. 3.2.7 + CUSUM)
# ============================================================

def _em_batch(observations, mu, sd, iterations: int = 60) -> np.ndarray:
    lam = np.ones(K) / K
    for _ in range(iterations):
        total = np.zeros(K)
        for a, b in observations:
            likelihood = np.exp(-0.5 * ((b - mu[:, a]) / sd[:, a]) ** 2) / sd[:, a] + 1e-12
            r = lam * likelihood
            total += r / r.sum()
        lam = np.maximum(total / len(observations), LAMBDA_FLOOR)
        lam /= lam.sum()
    return lam


class _DynamicRule:
    def __init__(self, mode: str, mu: np.ndarray, sd: np.ndarray, utility: np.ndarray):
        self.mode, self.mu, self.sd, self.utility = mode, mu, sd, utility
        self.lam = np.ones(K) / K
        self.s_plus = self.s_minus = 0.0
        self.buffer: List[Tuple[int, float]] = []
        self.alarms: List[int] = []

    def act(self) -> int:
        return alpha_dyn_index(self.utility, self.lam)

    def observe(self, t: int, a: int, b: float) -> None:
        mu, sd = self.mu[:, a], self.sd[:, a]
        mean = float(self.lam @ mu)
        variance = float(self.lam @ (sd ** 2 + (mu - mean) ** 2))
        z = (b - mean) / np.sqrt(variance)
        self.s_plus = max(0.0, self.s_plus + z - CUSUM_KAPPA)
        self.s_minus = max(0.0, self.s_minus - z - CUSUM_KAPPA)
        alarm = self.s_plus > CUSUM_H or self.s_minus > CUSUM_H
        self.buffer = (self.buffer + [(a, b)])[-EM_WINDOW:]
        if alarm:
            self.alarms.append(t)
            self.s_plus = self.s_minus = 0.0
        if self.mode == "alarm":
            if alarm and len(self.buffer) >= EM_MIN:
                self.lam = _em_batch(self.buffer, self.mu, self.sd)
            return
        likelihood = np.exp(-0.5 * ((b - mu) / sd) ** 2) / sd + 1e-12
        r = self.lam * likelihood
        r /= r.sum()
        self.lam = np.maximum((1 - ETA) * self.lam + ETA * r, LAMBDA_FLOOR)
        self.lam /= self.lam.sum()


RULES = ("fixed", "static", "continuous", "alarm")


@dataclass
class SimulationResult:
    runs: int
    losses: Dict[str, List[float]]           # rule -> mean loss per regime (R1..R4)
    overall: Dict[str, float]                # rule -> mean loss over the whole stream
    detection_delay: Dict[str, float]        # regime key (R2..R4) -> mean delay (steps), nan if never
    missed: Dict[str, int]                   # regime key -> runs without an alarm in that regime
    false_alarms_r1: float                   # mean alarms during R1 (200 steps)
    lambda_trace: np.ndarray = field(repr=False, default=None)   # (T, K), run 0, continuous rule
    alpha_trace: np.ndarray = field(repr=False, default=None)    # (T,), run 0, continuous rule


def simulate(
    measurement: PoolMeasurement,
    utility: np.ndarray,
    runs: int = 60,
    steps: int = STEPS_PER_REGIME,
) -> SimulationResult:
    """Stream of len(REGIMES) * steps attacks. The observed BER b_t is the BER
    measured on this photo for the drawn attack at the rule's current alpha;
    mu = those measurements, sigma = SIGMA_FLOOR (one photo has no spread
    across images)."""
    alphas = list(measurement.alphas)
    mu = measurement.ber
    sd = np.maximum(np.zeros_like(mu), SIGMA_FLOOR)
    fixed = alphas.index(FIXED_ALPHA)
    static = alpha_dyn_index(utility, np.ones(K) / K)
    oracle = utility.max(axis=1)
    total = steps * len(REGIMES)

    per_regime = {rule: [] for rule in RULES}
    delays = {r.key: [] for r in REGIMES[1:]}
    false_alarms = []
    lambda_trace = alpha_trace = None
    for run in range(runs):
        rng = np.random.default_rng(run)
        rules = {mode: _DynamicRule(mode, mu, sd, utility) for mode in ("continuous", "alarm")}
        loss = {rule: np.zeros(total) for rule in RULES}
        lam_run, alpha_run = np.zeros((total, K)), np.zeros(total)
        drawn = np.concatenate([rng.choice(K, size=steps, p=np.asarray(r.profile)) for r in REGIMES])
        for t in range(total):
            j = int(drawn[t])
            loss["fixed"][t] = oracle[j] - utility[j, fixed]
            loss["static"][t] = oracle[j] - utility[j, static]
            for mode, rule in rules.items():
                a = rule.act()
                if mode == "continuous":
                    lam_run[t], alpha_run[t] = rule.lam, alphas[a]
                loss[mode][t] = oracle[j] - utility[j, a]
                rule.observe(t, a, float(mu[j, a]))
        for rule in RULES:
            per_regime[rule].append([loss[rule][s * steps:(s + 1) * steps].mean() for s in range(len(REGIMES))])
        alarms = rules["alarm"].alarms
        false_alarms.append(len([x for x in alarms if x < steps]))
        for s, regime in enumerate(REGIMES[1:], start=1):
            hits = [x for x in alarms if steps * s <= x < steps * (s + 1)]
            delays[regime.key].append(hits[0] - steps * s if hits else np.nan)
        if run == 0:
            lambda_trace, alpha_trace = lam_run, alpha_run

    losses = {rule: list(np.mean(per_regime[rule], axis=0)) for rule in RULES}
    return SimulationResult(
        runs=runs,
        losses=losses,
        overall={rule: float(np.mean(per_regime[rule])) for rule in RULES},
        detection_delay={k: (float(np.nanmean(v)) if not np.all(np.isnan(v)) else float("nan"))
                         for k, v in delays.items()},
        missed={k: int(np.isnan(v).sum()) for k, v in delays.items()},
        false_alarms_r1=float(np.mean(false_alarms)),
        lambda_trace=lambda_trace,
        alpha_trace=alpha_trace,
    )


# ============================================================
# DISSERTATION REFERENCE NUMBERS (v36)
# ============================================================

# Table 4.5.7: mean loss from the ideal choice (lower is better).
TABLE_4_5_7 = (
    # (setting en, setting az, fixed, static, continuous, alarm-only, continuous vs static %)
    ("Protocol 1, 5 standard attacks", "1-ci protokol, 5 standart hücum", 0.0618, 0.0467, 0.0338, 0.0396, "−27.7"),
    ("Protocol 2, 5 standard attacks", "2-ci protokol, 5 standart hücum", 0.0425, 0.0190, 0.0198, 0.0197, "+4.2"),
    ("Protocol 2, 8 strong attacks", "2-ci protokol, 8 güclü hücum", 0.0416, 0.0207, 0.0189, 0.0200, "−8.5"),
)

# Graph 4.5.7: optimal alpha per attack (protocol 2, 200 images), pool order.
GRAPH_4_5_7 = {
    "medical": (10, 10, 5, 5, 5, 5, 10, 10),
    "heritage": (15, 10, 15, 25, 25, 15, 15, 15),
    "natural": (15, 15, 15, 25, 25, 25, 25, 25),
    "satellite": (15, 10, 15, 5, 5, 15, 15, 15),
}


# ============================================================
# ONE CALL FOR THE PAGE
# ============================================================

@dataclass
class DynamicChoice:
    context: DomainContext
    regime: Optional[Regime]          # None: no expected regime given (only analysed)
    measurement: PoolMeasurement
    utility: np.ndarray               # (K, A)
    static_alpha: float               # alpha_dyn of the uniform profile
    alpha: float                      # alpha_dyn of the chosen regime (static_alpha if none)
    rows: List[RegimeRow]
    simulation: Optional[SimulationResult] = None


def choose_dynamic(measurement: PoolMeasurement, context: DomainContext, regime_key: Optional[str]) -> DynamicChoice:
    utility = per_attack_utility(measurement, context)
    static_alpha, rows = regime_table(utility, measurement.alphas)
    regime = REGIMES_BY_KEY.get(regime_key) if regime_key else None
    alpha = static_alpha if regime is None else measurement.alphas[alpha_dyn_index(utility, regime.profile)]
    return DynamicChoice(context, regime, measurement, utility, static_alpha, alpha, rows)
