"""
The three levels of "hidden" from dissertation 4.7, for the user's photo
(no Streamlit):

    1. Visual invisibility    PSNR / WPSNR / SSIM, measured on this photo
    2. Statistical            NOT measurable on one photo: the dissertation's
       undetectability        steganalysis result (Table 4.7.1: SPAM-type
                              686-dimensional features, 800 clean / 800 marked
                              images per method and alpha) is shown for the
                              chosen method and alpha
    3. Protection by secret   measured on this photo as in 4.7.2: extraction
       information            with the right original vs a wrong original
                              (another photo brought to the same size), plus
                              the method's protection level (Table 4.7.3)

Not claimed (dissertation 4.7, introduction): cryptographic security, key
recovery attacks, adaptive steganalysis, active adversarial attacks.
The site's own XOR scrambling uses a fixed key that is in the public code,
so it adds no secrecy; it only makes every embedded pattern ~50% ones.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from core.lab import Embedded, _extract, wpsnr
from watermarking.metrics import calculate_ber, calculate_psnr, calculate_ssim

# Dissertation Table 4.7.1: detection error P_E (%) / AUC, 800 carriers.
TABLE_4_7_1: Dict[str, Dict[float, Tuple[float, float]]] = {
    "BLOCK-SVD": {10: (36.1, 0.686), 15: (28.1, 0.793), 20: (22.8, 0.859), 25: (24.0, 0.835), 30: (22.3, 0.853)},
    "DCT": {10: (9.4, 0.970), 15: (7.7, 0.975), 20: (6.0, 0.982), 25: (5.1, 0.985), 30: (4.3, 0.987)},
    "DCT-QIM": {10: (13.1, 0.946), 15: (11.3, 0.960), 20: (9.2, 0.968), 25: (8.0, 0.973), 30: (7.0, 0.977)},
    "DCT-SVD": {10: (22.4, 0.854), 15: (20.3, 0.877), 20: (18.8, 0.895), 25: (18.2, 0.896), 30: (17.8, 0.904)},
    "DWT": {10: (18.3, 0.894), 15: (16.2, 0.909), 20: (15.6, 0.918), 25: (14.9, 0.923), 30: (14.4, 0.926)},
    "DWT-SVD": {10: (15.4, 0.928), 15: (12.8, 0.946), 20: (11.1, 0.956), 25: (10.1, 0.962), 30: (8.6, 0.967)},
}

# Dissertation Table 4.7.3: secret needed to extract and protection level.
TABLE_4_7_3: Dict[str, Tuple[str, str, str, str]] = {
    # method: (secret en, secret az, protection en, protection az)
    "BLOCK-SVD": ("original image", "orijinal təsvir", "not recovered without the original", "orijinal olmadan bərpa olunmur"),
    "DCT": ("none", "yoxdur", "no protection", "qoruma yoxdur"),
    "DCT-QIM": ("secret key", "məxfi açar", "not recovered without the key", "açarsız bərpa olunmur"),
    "DCT-SVD": ("original image", "orijinal təsvir", "not recovered without the original", "orijinal olmadan bərpa olunmur"),
    "DWT": ("secret seed", "məxfi toxum", "not recovered without the seed", "toxumsuz bərpa olunmur"),
    "DWT-SVD": ("original image", "orijinal təsvir", "partly recovered without the original",
                "orijinal olmadan qismən bərpa olunur"),
}


@dataclass
class PrivacyReport:
    method: str
    alpha: float
    psnr: float
    wpsnr: float
    ssim: float
    detection_error_pct: Optional[float]     # Table 4.7.1; None if not tested there
    detection_auc: Optional[float]
    right_original_ber: float                # measured on this photo
    wrong_original_ber: float                # measured on this photo


def _wrong_original(shape) -> np.ndarray:
    """Another photo brought to the same size (as in 4.7.2): scikit-image's
    public-domain 'camera' picture."""
    import skimage.data

    other = np.asarray(skimage.data.camera(), dtype=np.uint8)
    return cv2.resize(other, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


def privacy_report(embedded: Embedded) -> PrivacyReport:
    original, marked = embedded.luma, embedded.marked_luma
    right = float(calculate_ber(embedded.bits, _extract(embedded, marked)))
    wrong_embedded = Embedded(embedded.method, embedded.alpha, embedded.key, _wrong_original(original.shape),
                              marked, embedded.bits, embedded.protected_rgb)
    wrong = float(calculate_ber(embedded.bits, _extract(wrong_embedded, marked)))
    stego = TABLE_4_7_1.get(embedded.method.upper(), {}).get(float(embedded.alpha))
    return PrivacyReport(
        method=embedded.method,
        alpha=embedded.alpha,
        psnr=float(calculate_psnr(original, marked)),
        wpsnr=wpsnr(original, marked),
        ssim=float(calculate_ssim(original, marked)),
        detection_error_pct=None if stego is None else stego[0],
        detection_auc=None if stego is None else stego[1],
        right_original_ber=right,
        wrong_original_ber=wrong,
    )
