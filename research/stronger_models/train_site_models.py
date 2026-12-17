"""Train the site's 6-method AWSRE models (core/awsre_models.py), evaluate
them with 5-fold host-grouped cross-validation, and write everything the
site reads into models/awsre_6method/:

    clean_quality_model.joblib, strategy_performance_model.joblib,
    attack_recovery_model.joblib, model_metadata.json, model_summary.json

Input: the compact tables made by export_compact_colab.py (Google Drive,
experiments/compact_for_models/five_*_part*.csv.gz).

Run from the repository root:
    python research/stronger_models/train_site_models.py DATA_DIR
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for extra in (ROOT, HERE):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from compare_models import OBJECTIVES, SEED, load, pareto_mask, utopia_distance, utopia_pick  # noqa: E402
from core.awsre_models import (  # noqa: E402
    AttackModel, CleanQualityModel, StrategyModel, _Boosters, _Design, attack_name,
)

# Same columns, in the same order, as core/recommender.py HOST_FEATURES and
# WATERMARK_FEATURES (not imported: importing the recommender loads models).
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

OUT = ROOT / "models" / "awsre_6method"
OLD_METHODS = ["DCT", "DCT-SVD", "DWT"]
PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_data_in_leaf=20,
              bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8, seed=SEED,
              verbose=-1, num_threads=0)
ROUNDS = 500


def fit(x: np.ndarray, y: np.ndarray) -> str:
    booster = lgb.train(PARAMS, lgb.Dataset(x, y), num_boost_round=ROUNDS)
    return booster.model_to_string()


def train_all(df: pd.DataFrame, design: _Design, attacks: list[str]) -> _Boosters:
    x = design.matrix(df)
    texts = {
        "clean_psnr": fit(x, df["clean_psnr"].to_numpy(float)),
        "clean_ssim": fit(x, df["clean_ssim"].to_numpy(float)),
        "log_clean_mse": fit(x, np.log(df["clean_mse"].to_numpy(float))),
        "log_embedding_time": fit(x, np.log(np.maximum(df["embedding_time_seconds"].to_numpy(float), 1e-6))),
    }
    for a in attacks:
        texts[f"ber__{a}"] = fit(x, df[f"ber__{a}"].to_numpy(float))
        texts[f"corr__{a}"] = fit(x, df[f"corr__{a}"].to_numpy(float))
    return _Boosters(texts)


def main(data_dir: str) -> None:
    df, _, ber_cols = load(data_dir, "five")
    # rename "ber__jpeg_90.0" -> "ber__jpeg_90" (same names as attack_name())
    rename = {}
    for col in [c for c in df.columns if c.startswith(("ber__", "corr__"))]:
        prefix, rest = col.split("__", 1)
        kind, param = rest.rsplit("_", 1)
        rename[col] = f"{prefix}__{attack_name(kind, float(param))}"
    df = df.rename(columns=rename)
    attacks = sorted({c.split("__", 1)[1] for c in rename.values() if c.startswith("ber__")})
    df = df.dropna(subset=[f"corr__{a}" for a in attacks] + ["clean_psnr", "clean_ssim"]).reset_index(drop=True)
    features = HOST_FEATURES + WATERMARK_FEATURES
    methods = sorted(df["method"].unique())
    alphas = sorted(float(a) for a in df["alpha"].unique())
    strategies = [(m, a) for m in methods for a in alphas]
    medians = df[features].median().to_numpy(float)
    design = _Design(features, methods, medians)
    print(f"rows {len(df)}, contexts {df['ctx_id'].nunique()}, hosts {df['image_hash'].nunique()}, "
          f"methods {methods}, attacks {len(attacks)}", flush=True)

    # ---------------------------------------------------------- cross-validation
    pred = np.zeros((len(df), 5))  # psnr, ssim, mse, ber, time
    att_pred = np.zeros((len(df), len(attacks)))
    t0 = time.time()
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(df, groups=df["image_hash"]), 1):
        boosters = train_all(df.iloc[tr], design, attacks)
        test = df.iloc[te]
        pred[te, :2] = CleanQualityModel(design, boosters).predict(test)
        pred[te, 2:] = StrategyModel(design, boosters, attacks).predict(test)
        x = design.matrix(test)
        att_pred[te] = np.column_stack([np.clip(boosters.predict(f"ber__{a}", x), 0, 1) for a in attacks])
        print(f"  fold {k}/5 ({time.time() - t0:.0f}s)", flush=True)

    actual_ber = df[[f"ber__{a}" for a in attacks]].to_numpy(float)
    r2 = {
        "clean_psnr": r2_score(df["clean_psnr"], pred[:, 0]),
        "clean_ssim": r2_score(df["clean_ssim"], pred[:, 1]),
        "clean_mse": r2_score(df["clean_mse"], pred[:, 2]),
        "mean_attack_ber": r2_score(df["mean_attack_ber"], pred[:, 3]),
        "embedding_time_seconds": r2_score(df["embedding_time_seconds"], pred[:, 4]),
        "attack_ber": r2_score(actual_ber.ravel(), att_pred.ravel()),
    }

    # ---------------------------------------------------------- recommendation
    df["_mse"], df["_ber"], df["_time"] = pred[:, 2], pred[:, 3], pred[:, 4]
    rows, fixed_hit, fixed_excess, hosts = [], [], [], []
    for _, g in df.groupby("ctx_id", sort=False):
        if len(g) != len(strategies):
            continue
        hosts.append(g["image_hash"].iloc[0])
        g = g.set_index(["method", "alpha"]).loc[strategies]
        actual = g[OBJECTIVES].to_numpy(float)
        predicted = g[["_mse", "_ber", "_time"]].to_numpy(float)
        mask = pareto_mask(actual)
        dist = utopia_distance(actual)
        oracle = int(np.argmin(np.where(mask, dist, np.inf)))
        pick = utopia_pick(predicted)
        old = np.array([s[0] in OLD_METHODS for s in strategies])
        old_idx = np.where(old)[0]
        old_pick = int(old_idx[utopia_pick(predicted[old_idx])])
        rows.append({"hit": mask[pick], "oracle": pick == oracle, "excess": dist[pick] - dist[oracle],
                     "old3_hit": mask[old_pick], "old3_excess": dist[old_pick] - dist[oracle],
                     "pick": strategies[pick], "oracle_pick": strategies[oracle]})
        fixed_hit.append(mask)
        fixed_excess.append(dist - dist[oracle])
    rec = pd.DataFrame(rows)
    fixed = pd.DataFrame({"method": [s[0] for s in strategies], "alpha": [s[1] for s in strategies],
                          "pareto_hit_rate": np.mean(fixed_hit, 0), "utopia_excess": np.mean(fixed_excess, 0)})
    best_ue = fixed.sort_values("utopia_excess").iloc[0]
    best_ph = fixed.sort_values(["pareto_hit_rate", "utopia_excess"], ascending=[False, True]).iloc[0]

    # paired host bootstrap vs the best fixed strategy (by utopia excess)
    b = strategies.index((best_ue["method"], best_ue["alpha"]))
    d_ue = rec["excess"].to_numpy() - np.array(fixed_excess)[:, b]
    d_hit = rec["hit"].to_numpy(float) - np.array(fixed_hit, float)[:, b]
    uh, inv = np.unique(hosts, return_inverse=True)
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(2000):
        w = np.bincount(rng.integers(0, len(uh), len(uh)), minlength=len(uh))[inv]
        boots.append(((w * d_hit).sum() / w.sum(), (w * d_ue).sum() / w.sum()))
    boots = np.array(boots)

    def share(col):
        s = rec[col].map(lambda p: p[0]).value_counts(normalize=True)
        return {k: round(float(v), 4) for k, v in s.items()}

    summary = {
        "version": "awsre_6method_lightgbm_v1",
        "evaluation": "5-fold cross-validation grouped by host image; every context is tested once by a model "
                      "that never saw its host image",
        "dataset_rows": int(len(df) * 17),
        "strategy_rows": int(len(df)),
        "hosts": int(df["image_hash"].nunique()),
        "hosts_by_dataset": {k: int(v) for k, v in df.groupby("dataset")["image_hash"].nunique().items()},
        "methods": methods, "alphas": alphas, "strategies": len(strategies),
        "r2": {k: float(v) for k, v in r2.items()},
        "recommendation": {
            "contexts": int(len(rec)),
            "pareto_hit_rate": float(rec["hit"].mean()),
            "oracle_match_rate": float(rec["oracle"].mean()),
            "mean_utopia_excess": float(rec["excess"].mean()),
            "best_fixed_strategy": {"method": best_ue["method"], "alpha": float(best_ue["alpha"]),
                                    "pareto_hit_rate": float(best_ue["pareto_hit_rate"]),
                                    "mean_utopia_excess": float(best_ue["utopia_excess"])},
            "best_fixed_by_pareto_hit": {"method": best_ph["method"], "alpha": float(best_ph["alpha"]),
                                         "pareto_hit_rate": float(best_ph["pareto_hit_rate"]),
                                         "mean_utopia_excess": float(best_ph["utopia_excess"])},
            "paired_vs_best_fixed": {
                "pareto_hit_diff": float(d_hit.mean()),
                "pareto_hit_diff_ci95": [float(np.percentile(boots[:, 0], q)) for q in (2.5, 97.5)],
                "utopia_excess_diff": float(d_ue.mean()),
                "utopia_excess_diff_ci95": [float(np.percentile(boots[:, 1], q)) for q in (2.5, 97.5)],
            },
            "old3_only_pareto_hit_rate_within_all": float(rec["old3_hit"].mean()),
            "old3_only_mean_utopia_excess": float(rec["old3_excess"].mean()),
            "awsre_pick_share_by_method": share("pick"),
            "oracle_pick_share_by_method": share("oracle_pick"),
            "distinct_awsre_picks": int(rec["pick"].nunique()),
        },
        "fixed_strategies": fixed.sort_values("utopia_excess").round(4).to_dict(orient="records"),
    }
    print(json.dumps({k: summary[k] for k in ("r2", "recommendation")}, indent=2, default=float), flush=True)

    # ---------------------------------------------------------- final models
    boosters = train_all(df, design, attacks)
    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(CleanQualityModel(design, boosters.__class__(
        {k: v for k, v in boosters.texts.items() if k.startswith("clean_")})), OUT / "clean_quality_model.joblib", compress=3)
    joblib.dump(StrategyModel(design, boosters.__class__(
        {k: v for k, v in boosters.texts.items() if k.startswith(("log_", "ber__"))}), attacks),
        OUT / "strategy_performance_model.joblib", compress=3)
    joblib.dump(AttackModel(design, boosters.__class__(
        {k: v for k, v in boosters.texts.items() if k.startswith(("ber__", "corr__"))}), attacks),
        OUT / "attack_recovery_model.joblib", compress=3)
    metadata = {
        "version": summary["version"], "random_seed": SEED,
        "model_family": "LightGBM (core/awsre_models.py)",
        "lightgbm_params": {**PARAMS, "num_boost_round": ROUNDS},
        "clean_features": features + ["alpha", "method"],
        "strategy_features": features + ["alpha", "method"],
        "attack_features": features + ["alpha", "method", "attack_parameter_numeric", "attack_type"],
        "strategy_targets": OBJECTIVES, "attacks": attacks,
        "alpha_domain": alphas, "methods": methods,
    }
    (OUT / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (OUT / "model_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    for p in sorted(OUT.glob("*")):
        print(f"  {p.name}: {p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1])
