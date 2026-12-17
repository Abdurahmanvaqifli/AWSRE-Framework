"""
AWSRE user-priority mode (dissertation 3.3, eq. 3.3.4) helpers (no Streamlit).

The models predict three objectives for every (method, alpha):

    MSE   pred_clean_mse               (lower = less visible change)
    BER   pred_mean_attack_ber         (lower = mark survives attacks)
    time  pred_embedding_time_seconds  (lower = faster)

Without a priority AWSRE picks the Pareto-optimal strategy closest to the
utopia point (eq. 3.3.3). With a priority vector w (w_k >= 0, sum 1) it
picks the strategy with the smallest weighted sum of the objectives,
min-max normalised over all candidates (eq. 3.3.4); with every w_k > 0 that
strategy is always Pareto-optimal.

The application-domain contexts (medical, cultural heritage, ...) belong to
the OTHER novelty, the domain-priority alpha selection: core/domain_priority.py.

explain_choice() only reports numbers the models produced. It does not say
WHY the models predict what they predict.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from core.recommender import OBJECTIVE_COLUMNS, select_utopia_candidate

OBJECTIVE_KEYS = ("invisibility", "robustness", "speed")


def pick(candidates: pd.DataFrame, weights: Optional[Sequence[float]]) -> int:
    """Row index (position) of the strategy chosen with these weights, from
    the predictions already made (nothing is predicted again)."""
    objectives = candidates[OBJECTIVE_COLUMNS].to_numpy(dtype=float)
    winner, _, _ = select_utopia_candidate(objectives, weights)
    return winner


def priority_picks(candidates: pd.DataFrame, weights: Optional[Sequence[float]]) -> pd.DataFrame:
    """The strategy chosen without a priority (3.3.3), with equal weights
    (3.3.4, w = 1/3 each) and with the user's weights, from the same
    predictions."""
    rows = []
    for key, w in (("none", None), ("equal", (1.0, 1.0, 1.0)), ("user", weights)):
        if key == "user" and w is None:
            continue
        row = candidates.iloc[pick(candidates, w)]
        rows.append({
            "rule": key,
            "weights": None if w is None else tuple(float(x) / sum(w) for x in w),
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
