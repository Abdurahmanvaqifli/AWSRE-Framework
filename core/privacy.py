"""
Three levels of "hiding", each MEASURED on the user's photo (no Streamlit):

    1. Visual invisibility      PSNR / WPSNR / SSIM of protected vs original
    2. Statistical traces       how much first-order statistics change:
                                luminance histogram and 8x8 block-DCT AC
                                coefficient histogram (KL divergence, bits)
    3. Key dependence           BER when the mark is read with wrong keys

What is NOT claimed, and the page says so: no trained steganalyser was run,
so statistical undetectability is not claimed; the key is a small integer
seed for XOR scrambling, not a cryptographic key; there is no defence
against active attacks (removal, collusion, ambiguity / copy attacks).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from core.lab import Embedded, _extract, wpsnr
from core.protect import scramble
from watermarking.metrics import calculate_ber, calculate_psnr, calculate_ssim

AC_RANGE = 50          # AC coefficients clipped to [-50, 50] for the histogram
WRONG_KEYS = 50        # how many random wrong keys are tried


def _kl_bits(p_counts: np.ndarray, q_counts: np.ndarray) -> float:
    """KL(P || Q) in bits with add-one smoothing (no empty bins)."""
    p = (p_counts + 1.0) / (p_counts.sum() + p_counts.size)
    q = (q_counts + 1.0) / (q_counts.sum() + q_counts.size)
    return float(np.sum(p * np.log2(p / q)))


def _block_dct_ac(luma: np.ndarray) -> np.ndarray:
    height, width = (luma.shape[0] // 8) * 8, (luma.shape[1] // 8) * 8
    blocks = luma[:height, :width].astype(np.float32) - 128.0
    blocks = blocks.reshape(height // 8, 8, width // 8, 8).swapaxes(1, 2).reshape(-1, 8, 8)
    coefficients = np.stack([cv2.dct(block) for block in blocks])
    mask = np.ones((8, 8), dtype=bool)
    mask[0, 0] = False          # drop DC
    return np.rint(coefficients[:, mask]).ravel()


@dataclass
class PrivacyReport:
    psnr: float
    wpsnr: float
    ssim: float
    histogram_kl_bits: float
    dct_ac_kl_bits: float
    right_key_ber: float
    wrong_key_mean_ber: float
    wrong_key_min_ber: float
    wrong_keys_tried: int
    # Yardstick: the same two statistics for a JPEG q90 save of the
    # ORIGINAL (an everyday change nobody calls a watermark).
    jpeg90_histogram_kl_bits: float
    jpeg90_dct_ac_kl_bits: float


def privacy_report(embedded: Embedded, seed: int = 2026) -> PrivacyReport:
    original, marked = embedded.luma, embedded.marked_luma

    hist_original = np.bincount(original.ravel(), minlength=256).astype(float)
    hist_marked = np.bincount(marked.ravel(), minlength=256).astype(float)

    bins = np.arange(-AC_RANGE, AC_RANGE + 2) - 0.5
    ac_original = np.histogram(np.clip(_block_dct_ac(original), -AC_RANGE, AC_RANGE), bins=bins)[0].astype(float)
    ac_marked = np.histogram(np.clip(_block_dct_ac(marked), -AC_RANGE, AC_RANGE), bins=bins)[0].astype(float)

    _, encoded = cv2.imencode(".jpg", original, [cv2.IMWRITE_JPEG_QUALITY, 90])
    jpeg = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    hist_jpeg = np.bincount(jpeg.ravel(), minlength=256).astype(float)
    ac_jpeg = np.histogram(np.clip(_block_dct_ac(jpeg), -AC_RANGE, AC_RANGE), bins=bins)[0].astype(float)

    extracted = _extract(embedded, marked)               # scrambled bits read back
    true_mark = scramble(embedded.bits, embedded.key)
    right = float(calculate_ber(true_mark, scramble(extracted, embedded.key)))
    generator = np.random.default_rng(seed)
    wrong_keys = [int(k) for k in generator.integers(0, 2 ** 31 - 1, size=WRONG_KEYS) if int(k) != embedded.key]
    wrong = [float(calculate_ber(true_mark, scramble(extracted, key))) for key in wrong_keys]

    return PrivacyReport(
        psnr=float(calculate_psnr(original, marked)),
        wpsnr=wpsnr(original, marked),
        ssim=float(calculate_ssim(original, marked)),
        histogram_kl_bits=_kl_bits(hist_original, hist_marked),
        dct_ac_kl_bits=_kl_bits(ac_original, ac_marked),
        right_key_ber=right,
        wrong_key_mean_ber=float(np.mean(wrong)),
        wrong_key_min_ber=float(np.min(wrong)),
        wrong_keys_tried=len(wrong),
        jpeg90_histogram_kl_bits=_kl_bits(hist_original, hist_jpeg),
        jpeg90_dct_ac_kl_bits=_kl_bits(ac_original, ac_jpeg),
    )
