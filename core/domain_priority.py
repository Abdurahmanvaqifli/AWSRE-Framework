"""
Domain-priority adaptive alpha selection: the dissertation's FIRST scientific
novelty (section 3.2), run on the user's photo (no Streamlit).

When the application domain is known, its priorities are a weight profile
over four measured criteria (Table 3.2.1, fuzzy AHP, delta = 1):

                         PSNR    SSIM    BER     Correlation
    Medical images       0.413   0.413   0.100   0.074
    Cultural heritage    0.278   0.278   0.278   0.167
    Natural images       0.178   0.322   0.322   0.178
    Satellite / military 0.441   0.144   0.271   0.144

For every tested alpha the photo is really embedded and attacked with the
protocol of 3.2.2 (JPEG Q=70, Gaussian noise sigma = 2, 3, 5, 7x7 Gaussian
blur). PSNR and SSIM are measured on the clean protected photo, BER and
correlation are averaged over the five attacks. Each criterion is min-max
normalised over the tested alphas (eq. 3.2.1 / 3.2.2, BER as a cost) and

    U_c(alpha) = w_P z_PSNR + w_S z_SSIM + w_B z_BER + w_C z_Corr   (3.2.3)
    alpha*_c   = argmax_alpha U_c(alpha)                             (3.2.4)

Embedding scheme: Block-SVD (the first singular value of every 8x8 block is
changed by alpha; non-blind extraction), the scheme of the dissertation's
second protocol, with its alpha set A2 = {5, 10, 15, 20, 25, 30, 40, 50}.

Difference to the dissertation: there the normalisation runs over the 50
images of a context; here it runs over this one photo, so alpha* is this
photo's choice, not the context's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.lab import embed_luma
from core.protect import DEFAULT_KEY, _binary
from watermarking.metrics import calculate_ber, calculate_correlation, calculate_psnr, calculate_ssim
from watermarking.registry import create_watermarker

DOMAIN_METHOD = "BLOCK-SVD"
DOMAIN_ALPHAS: Tuple[float, ...] = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0)
DOMAIN_ATTACKS: Tuple[Tuple[str, float], ...] = (
    ("jpeg", 70),
    ("gaussian_noise", 2.0),     # values > 1 are pixel standard deviations
    ("gaussian_noise", 3.0),
    ("gaussian_noise", 5.0),
    ("gaussian_blur", 7),
)
ATTACK_SEED = 2026


@dataclass(frozen=True)
class DomainContext:
    key: str
    name_en: str
    name_az: str
    weights: Tuple[float, float, float, float]   # PSNR, SSIM, BER, correlation
    reason_en: str
    reason_az: str


# Table 3.2.1 of the dissertation; reasons summarise 3.2.3.
DOMAIN_CONTEXTS: List[DomainContext] = [
    DomainContext(
        "medical", "Medical images", "Tibbi təsvirlər", (0.413, 0.413, 0.100, 0.074),
        "Diagnostic information must not change: invisibility carries 82.6% of the weight.",
        "Diaqnostik məlumat dəyişməməlidir: çəkinin 82,6%-i görünməzlikdədir.",
    ),
    DomainContext(
        "heritage", "Cultural heritage", "Mədəni irs", (0.278, 0.278, 0.278, 0.167),
        "Ownership must be provable without harming the artwork: balanced.",
        "Sahiblik əsəri pozmadan sübut olunmalıdır: balanslı.",
    ),
    DomainContext(
        "natural", "Natural images", "Təbii təsvirlər", (0.178, 0.322, 0.322, 0.178),
        "General use: SSIM (closer to perceived quality) and BER are preferred.",
        "Ümumi istifadə: SSIM (qavranılan keyfiyyətə yaxın) və BER üstündür.",
    ),
    DomainContext(
        "satellite", "Satellite / military images", "Peyk/hərbi təsvirlər", (0.441, 0.144, 0.271, 0.144),
        "Pixel values must change minimally and the mark must survive transmission: PSNR, then BER.",
        "Piksel qiymətləri minimal dəyişməli, nişan ötürülmədən sağ çıxmalıdır: PSNR, sonra BER.",
    ),
]
DOMAIN_CONTEXTS_BY_KEY: Dict[str, DomainContext] = {c.key: c for c in DOMAIN_CONTEXTS}


@dataclass
class AlphaRow:
    alpha: float
    psnr: float
    ssim: float
    ber: float           # mean over the five attacks
    correlation: float   # mean over the five attacks
    z: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    utility: float = 0.0


@dataclass
class DomainChoice:
    context: DomainContext
    method: str
    alpha: float
    rows: List[AlphaRow]


def measure_alphas(
    photo: np.ndarray,
    mark: np.ndarray,
    alphas: Sequence[float] = DOMAIN_ALPHAS,
    method: str = DOMAIN_METHOD,
    key: int = DEFAULT_KEY,
    progress: Optional[Callable[[float], None]] = None,
) -> List[AlphaRow]:
    """Embed every alpha and measure the four criteria (protocol 3.2.2)."""
    from core.lab import apply_lab_attack

    rows = []
    for position, alpha in enumerate(alphas):
        embedded = embed_luma(photo, mark, method, float(alpha), key)
        algorithm = create_watermarker(method, alpha=float(alpha))
        bers, correlations = [], []
        for attack, parameter in DOMAIN_ATTACKS:
            if attack == "gaussian_noise":
                from attacks.pipeline import apply_attack_array

                attacked = np.asarray(apply_attack_array(embedded.marked_luma, attack, parameter, seed=ATTACK_SEED),
                                      dtype=np.uint8)
            else:
                attacked = apply_lab_attack(embedded.marked_luma, attack, parameter)
            extracted = _binary(algorithm.extract(embedded.luma, attacked, embedded.bits.shape).extracted_watermark)
            bers.append(float(calculate_ber(embedded.bits, extracted)))
            correlations.append(float(calculate_correlation(embedded.bits, extracted)))
        rows.append(AlphaRow(
            alpha=float(alpha),
            psnr=float(calculate_psnr(embedded.luma, embedded.marked_luma)),
            ssim=float(calculate_ssim(embedded.luma, embedded.marked_luma)),
            ber=float(np.mean(bers)),
            correlation=float(np.mean(correlations)),
        ))
        if progress:
            progress((position + 1) / len(alphas))
    return rows


def _minmax(values: np.ndarray, cost: bool = False) -> np.ndarray:
    span = values.max() - values.min()
    if span == 0:
        return np.ones_like(values)
    return (values.max() - values) / span if cost else (values - values.min()) / span


def choose_alpha(rows: List[AlphaRow], context: DomainContext, method: str = DOMAIN_METHOD) -> DomainChoice:
    """Eq. (3.2.1)-(3.2.4) on already measured rows (nothing is re-measured)."""
    psnr = _minmax(np.array([r.psnr for r in rows]))
    ssim = _minmax(np.array([r.ssim for r in rows]))
    ber = _minmax(np.array([r.ber for r in rows]), cost=True)
    corr = _minmax(np.array([r.correlation for r in rows]))
    w_p, w_s, w_b, w_c = context.weights
    scored = []
    for i, row in enumerate(rows):
        z = (float(psnr[i]), float(ssim[i]), float(ber[i]), float(corr[i]))
        scored.append(AlphaRow(row.alpha, row.psnr, row.ssim, row.ber, row.correlation,
                               z, w_p * z[0] + w_s * z[1] + w_b * z[2] + w_c * z[3]))
    best = max(scored, key=lambda r: (r.utility, -r.alpha))
    return DomainChoice(context, method, best.alpha, scored)
