"""
Priorities of the application domain -> weights of AWSRE's three objectives
(no Streamlit).

The models predict exactly three objectives for every (method, alpha):

    invisibility  pred_clean_mse               (lower = less visible change)
    robustness    pred_mean_attack_ber         (lower = mark survives attacks)
    speed         pred_embedding_time_seconds  (lower = faster)

The user's priorities are weights on these three. They never change the
Pareto front (which strategies are not beaten on all three at once); they
only change which Pareto-optimal strategy is closest to the ideal point.
Equal weights are the dissertation's rule, and the 94.7% Pareto-hit result
was measured with them.

The scenario weights below are design assumptions of this site (a reading
of what each domain cares about), not values learned from data. The page
shows them openly so they can be questioned.

explain_choice() only reports numbers the models produced: where the
chosen strategy ranks on each objective among the Pareto-optimal ones, and
what the nearest alternatives would gain and lose. It does not say WHY the
models predict what they predict.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from core.recommender import OBJECTIVE_COLUMNS, select_utopia_candidate

OBJECTIVE_KEYS = ("invisibility", "robustness", "speed")


@dataclass(frozen=True)
class Scenario:
    key: str
    weights: Tuple[float, float, float]   # invisibility, robustness, speed
    name_en: str
    name_az: str
    reason_en: str
    reason_az: str


SCENARIOS: List[Scenario] = [
    Scenario(
        "balanced", (1.0, 1.0, 1.0),
        "Balanced (dissertation rule)", "Balanslı (dissertasiya qaydası)",
        "Equal weights: the rule the 94.7% Pareto-hit result was measured with.",
        "Bərabər çəkilər: 94,7% Pareto nəticəsi bu qayda ilə ölçülüb.",
    ),
    Scenario(
        "medical", (4.0, 1.0, 0.5),
        "Medical image", "Tibbi təsvir",
        "Diagnostic detail must not change, so invisibility dominates.",
        "Diaqnostik detal dəyişməməlidir, ona görə görünməzlik üstündür.",
    ),
    Scenario(
        "copyright", (1.0, 4.0, 0.5),
        "Copyright", "Müəllif hüququ",
        "The mark must survive copying and editing, so robustness dominates.",
        "Nişan surətçıxarma və redaktədən sağ çıxmalıdır, ona görə dayanıqlılıq üstündür.",
    ),
    Scenario(
        "social", (1.0, 3.0, 1.5),
        "Social media", "Sosial şəbəkə",
        "Platforms recompress photos and many photos are posted, so robustness, then speed.",
        "Platformalar şəkli yenidən sıxır və çox şəkil paylaşılır: əvvəlcə dayanıqlılıq, sonra sürət.",
    ),
    Scenario(
        "archive", (3.0, 2.0, 0.0),
        "Archive", "Arxiv",
        "Long-term quality and integrity matter; time does not.",
        "Uzunmüddətli keyfiyyət və bütövlük vacibdir; vaxt vacib deyil.",
    ),
]
SCENARIOS_BY_KEY: Dict[str, Scenario] = {s.key: s for s in SCENARIOS}


def pick(candidates: pd.DataFrame, weights: Optional[Sequence[float]]) -> int:
    """Row index (position) of the strategy chosen with these weights, from
    the predictions already made (nothing is predicted again)."""
    objectives = candidates[OBJECTIVE_COLUMNS].to_numpy(dtype=float)
    winner, _, _ = select_utopia_candidate(objectives, weights)
    return winner


def scenario_picks(candidates: pd.DataFrame) -> pd.DataFrame:
    """Which strategy each scenario would choose for this photo."""
    rows = []
    for scenario in SCENARIOS:
        row = candidates.iloc[pick(candidates, scenario.weights)]
        rows.append({
            "scenario": scenario.key,
            "weights": scenario.weights,
            "method": str(row["method"]),
            "alpha": float(row["alpha"]),
            "pred_clean_psnr": float(row["pred_clean_psnr"]),
            "pred_mean_attack_ber": float(row["pred_mean_attack_ber"]),
            "pred_embedding_time_seconds": float(row["pred_embedding_time_seconds"]),
        })
    return pd.DataFrame(rows)


@dataclass
class Alternative:
    method: str
    alpha: float
    psnr_gain_db: float     # alternative minus chosen (+ = more invisible)
    ber_gain: float         # chosen minus alternative (+ = alternative more robust)
    time_gain_s: float      # chosen minus alternative (+ = alternative faster)


@dataclass
class ChoiceFacts:
    n_candidates: int
    n_pareto: int
    ranks: Dict[str, int]          # rank of the chosen one among Pareto points, 1 = best
    alternatives: List[Alternative]


def explain_choice(candidates: pd.DataFrame, winner_position: int, n_alternatives: int = 2) -> ChoiceFacts:
    """Facts about the chosen strategy, computed only from the models'
    predictions for this photo."""
    pareto = candidates[candidates["pareto_optimal"]] if "pareto_optimal" in candidates else candidates
    winner = candidates.iloc[winner_position]
    ranks = {}
    for key, column in zip(OBJECTIVE_KEYS, OBJECTIVE_COLUMNS):
        ranks[key] = int((pareto[column] < winner[column] - 1e-12).sum()) + 1

    others = pareto.drop(index=candidates.index[winner_position], errors="ignore")
    normalised = others[OBJECTIVE_COLUMNS].to_numpy(dtype=float)
    span = np.ptp(pareto[OBJECTIVE_COLUMNS].to_numpy(dtype=float), axis=0)
    span[span == 0] = 1.0
    distance = np.linalg.norm((normalised - winner[OBJECTIVE_COLUMNS].to_numpy(dtype=float)) / span, axis=1)
    nearest = others.iloc[np.argsort(distance)[:n_alternatives]]

    alternatives = [
        Alternative(
            method=str(row["method"]),
            alpha=float(row["alpha"]),
            psnr_gain_db=float(row["pred_clean_psnr"] - winner["pred_clean_psnr"]),
            ber_gain=float(winner["pred_mean_attack_ber"] - row["pred_mean_attack_ber"]),
            time_gain_s=float(winner["pred_embedding_time_seconds"] - row["pred_embedding_time_seconds"]),
        )
        for _, row in nearest.iterrows()
    ]
    return ChoiceFacts(len(candidates), int(len(pareto)), ranks, alternatives)
