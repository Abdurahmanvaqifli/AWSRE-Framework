"""Compact AWSRE prediction models (6 methods x 5 alpha = 30 strategies).

Trained by research/stronger_models/train_site_models.py. Each class has
the same ``predict(DataFrame) -> ndarray`` interface as the scikit-learn
pipelines it replaces, so core/recommender.py uses them unchanged:

* CleanQualityModel.predict  -> [clean_psnr, clean_ssim]
* StrategyModel.predict      -> [clean_mse, mean_attack_ber, embedding_time]
* AttackModel.predict        -> [attack_ber, attack_correlation]

What is different from the dissertation's 3-method models (reported in
research/stronger_models/NETICELER.md, 5-fold host-grouped CV):
* LightGBM boosters instead of one large ExtraTrees forest;
* MSE and time are learned on a log scale;
* robustness: one model per training attack; the mean attack BER is the
  mean of the 16 per-attack predictions;
* method x alpha and method x log(image size) are given as inputs.

The boosters are stored as LightGBM model text, so loading needs only
numpy, pandas and lightgbm (no scikit-learn version pinning).
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

ATTACK_KEY = Tuple[str, float]


class _Design:
    """Turns the recommender's feature frame into the numeric matrix the
    boosters were trained on."""

    def __init__(self, features: Sequence[str], methods: Sequence[str], medians: Sequence[float]):
        self.features = list(features)
        self.methods = list(methods)
        self.medians = np.asarray(medians, dtype=float)

    def matrix(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame[self.features].to_numpy(dtype=float)
        x = np.where(np.isnan(x), self.medians, x)
        alpha = frame["alpha"].to_numpy(dtype=float)[:, None]
        method = frame["method"].astype(str).to_numpy()
        onehot = np.stack([(method == m).astype(float) for m in self.methods], axis=1)
        pixels = (frame["host_width"].to_numpy(dtype=float) * frame["host_height"].to_numpy(dtype=float))
        log_pixels = np.log(np.maximum(pixels, 1.0))[:, None]
        return np.hstack([x, alpha, onehot, onehot * alpha, log_pixels, onehot * log_pixels])


class _Boosters:
    """LightGBM boosters kept as model text, built on first use."""

    def __init__(self, texts: Dict[str, str]):
        self.texts = dict(texts)
        self._live: Dict[str, object] = {}

    def __getstate__(self):
        return {"texts": self.texts}

    def __setstate__(self, state):
        self.texts = state["texts"]
        self._live = {}

    def predict(self, name: str, x: np.ndarray) -> np.ndarray:
        booster = self._live.get(name)
        if booster is None:
            import lightgbm as lgb

            booster = lgb.Booster(model_str=self.texts[name])
            self._live[name] = booster
        return np.asarray(booster.predict(x), dtype=float)


def attack_name(attack_type: str, parameter: float) -> str:
    return f"{attack_type}_{float(parameter):g}"


class CleanQualityModel:
    def __init__(self, design: _Design, boosters: _Boosters):
        self.design, self.boosters = design, boosters

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        x = self.design.matrix(frame)
        psnr = self.boosters.predict("clean_psnr", x)
        ssim = np.clip(self.boosters.predict("clean_ssim", x), 0.0, 1.0)
        return np.column_stack([psnr, ssim])


class StrategyModel:
    def __init__(self, design: _Design, boosters: _Boosters, attacks: List[str]):
        self.design, self.boosters, self.attacks = design, boosters, list(attacks)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        x = self.design.matrix(frame)
        mse = np.exp(self.boosters.predict("log_clean_mse", x))
        ber = np.mean([np.clip(self.boosters.predict(f"ber__{a}", x), 0.0, 1.0) for a in self.attacks], axis=0)
        seconds = np.exp(self.boosters.predict("log_embedding_time", x))
        return np.column_stack([mse, ber, seconds])


class AttackModel:
    """Per-attack BER and correlation, for the 16 training attacks only."""

    def __init__(self, design: _Design, boosters: _Boosters, attacks: List[str]):
        self.design, self.boosters, self.attacks = design, boosters, list(attacks)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        x = self.design.matrix(frame)
        names = [attack_name(t, p) for t, p in zip(frame["attack_type"], frame["attack_parameter_numeric"])]
        out = np.full((len(frame), 2), np.nan)
        for name in set(names):
            if name not in self.attacks:
                raise ValueError(f"No model for attack '{name}'; trained attacks: {self.attacks}")
            rows = np.array([n == name for n in names])
            out[rows, 0] = np.clip(self.boosters.predict(f"ber__{name}", x[rows]), 0.0, 1.0)
            out[rows, 1] = np.clip(self.boosters.predict(f"corr__{name}", x[rows]), 0.0, 1.0)
        return out
