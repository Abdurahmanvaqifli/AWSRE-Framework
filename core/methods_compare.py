"""
Every embedding method in the code, measured side by side on the same photo
(no Streamlit, no prediction).

Only DCT, DWT and DCT-SVD are in the trained recommender (the dissertation's
3-method models, decision 2026-11-15). DWT-SVD, Block-SVD and DCT-QIM are
measured here for comparison only. DFT / DFT-DWT (dissertation 4.2.4) and
the autoencoder (2.3) were separate experiments and are not in this code.

Each strategy uses the same mark, key, alpha value, the 16 training attacks
and seed 2026, so the numbers are comparable within this photo. Note that
alpha is each method's own strength parameter: equal alpha does not mean
equal distortion across methods, which is why the chart plots measured
PSNR, not alpha.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import numpy as np

from core.lab import embed_luma, wpsnr
from core.protect import DEFAULT_KEY, measure_strategy
from core.recommender import TRAINED_ALPHAS, TRAINED_METHODS, method_fits

ALL_METHODS = ["DCT", "DWT", "DCT-SVD", "DWT-SVD", "BLOCK-SVD", "DCT-QIM"]
NOT_IMPLEMENTED = ["DFT", "Autoencoder"]


@dataclass
class MethodResult:
    method: str
    alpha: float
    in_recommender: bool
    psnr: float
    wpsnr: float
    ssim: float
    clean_ber: float
    mean_attack_ber: float
    attacks_survived: int       # of the 16, BER <= threshold
    embed_seconds: float


def compare_methods(
    photo: np.ndarray,
    mark: np.ndarray,
    alphas: Optional[Sequence[float]] = None,
    methods: Optional[Sequence[str]] = None,
    key: int = DEFAULT_KEY,
    progress: Optional[Callable[[float], None]] = None,
    found_threshold: float = 0.30,
) -> List[MethodResult]:
    alphas = list(alphas or TRAINED_ALPHAS)
    height, width = photo.shape[:2]
    usable = [m for m in (methods or ALL_METHODS) if method_fits(m, height, width)]
    jobs = [(m, float(a)) for m in usable for a in alphas]
    results = []
    for position, (method, alpha) in enumerate(jobs):
        started = time.perf_counter()
        embedded = embed_luma(photo, mark, method, alpha, key)
        embed_seconds = time.perf_counter() - started
        measured = measure_strategy(photo, mark, method, alpha, key)
        results.append(MethodResult(
            method=method,
            alpha=alpha,
            in_recommender=method in TRAINED_METHODS,
            psnr=measured["psnr"],
            wpsnr=wpsnr(embedded.luma, embedded.marked_luma),
            ssim=measured["ssim"],
            clean_ber=measured["clean_ber"],
            mean_attack_ber=measured["mean_attack_ber"],
            attacks_survived=sum(o.ber <= found_threshold for o in measured["attacks"]),
            embed_seconds=embed_seconds,
        ))
        if progress:
            progress((position + 1) / len(jobs))
    return results
