"""Stronger BER and time models for AWSRE, compared honestly with the
current models and with fixed strategies.

Input: the compact strategy-level tables made by
``export_compact_colab.py`` (one row per host x watermark x method x alpha,
with the BER of each attack as its own column).

Everything is evaluated with 5-fold cross-validation grouped by host image
(no host is in train and test at the same time). For each fold:

* baseline  = the current design: one ExtraTrees model, 3 outputs
  (clean_mse, mean_attack_ber, embedding_time), raw targets;
* improved  = separate models per objective:
    - MSE  : ExtraTrees on log(MSE);
    - BER  : one model per attack on the attack's BER, averaged
             (mean of 16 attack predictions = mean attack BER);
    - time : ExtraTrees on log(time), with image size features.
  Model family for BER/time is chosen from {ExtraTrees, LightGBM} by
  inner score, reported in the output.

Recommendation metrics on every test context (all strategies measured):
* Pareto hit       : picked strategy is on the real Pareto front;
* oracle match     : same strategy as the ideal-point pick on real values;
* utopia excess    : real normalised distance to the ideal point of the
                     pick minus that of the oracle pick (0 = perfect);
the same metrics for every fixed strategy (always one method and alpha).

Run:  python research/stronger_models/compare_models.py DATA_DIR TAG [OUT_DIR]
      TAG is "five" or "three".
"""
from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

try:
    import lightgbm as lgb
except ImportError:  # optional
    lgb = None

OBJECTIVES = ["clean_mse", "mean_attack_ber", "embedding_time_seconds"]
SEED = 2026


# ----------------------------------------------------------------------------- data
def load(data_dir: str, tag: str) -> tuple[pd.DataFrame, list[str], list[str]]:
    def read(name):
        files = sorted(glob.glob(f"{data_dir}/{tag}_{name}_part*.csv.gz"))
        if not files:
            raise FileNotFoundError(f"{data_dir}/{tag}_{name}_part*.csv.gz")
        return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    ctx, strat = read("contexts"), read("strategies")
    df = strat.merge(ctx, on="ctx_id", how="inner")
    ber_cols = sorted(c for c in df.columns if c.startswith("ber__"))
    df["mean_attack_ber"] = df[ber_cols].mean(axis=1)
    df["alpha"] = df["alpha"].astype(float)
    df = df.dropna(subset=["clean_mse", "embedding_time_seconds"] + ber_cols)
    df = df[df["clean_mse"] > 0]
    features = [c for c in ctx.columns if c.startswith("host_") or (
        c.startswith("watermark_") and c not in ("watermark_hash", "watermark_name", "watermark_pair_index"))]
    if "actual_watermark_size" in ctx.columns:
        features.append("actual_watermark_size")
    features = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    return df.reset_index(drop=True), features, ber_cols


def design(df: pd.DataFrame, features: list[str], methods: list[str], extra: bool) -> np.ndarray:
    """Numeric matrix: context features + alpha + method one-hot
    (+ method x alpha interactions and log-size when ``extra``)."""
    blocks = [df[features].to_numpy(float), df[["alpha"]].to_numpy(float)]
    onehot = np.stack([(df["method"] == m).to_numpy(float) for m in methods], axis=1)
    blocks.append(onehot)
    if extra:
        blocks.append(onehot * df[["alpha"]].to_numpy(float))
        pixels = (df["host_width"] * df["host_height"]).to_numpy(float) if {"host_width", "host_height"} <= set(df) \
            else df.get("host_resolution", pd.Series(np.ones(len(df)))).to_numpy(float)
        blocks.append(np.log(np.maximum(pixels, 1))[:, None])
        blocks.append(onehot * np.log(np.maximum(pixels, 1))[:, None])
    X = np.hstack(blocks)
    if np.isnan(X).any():  # median-impute, as the current pipeline does
        med = np.nan_to_num(np.nanmedian(X, axis=0))
        X = np.where(np.isnan(X), med, X)
    return X


def et(trees=200, leaf=5):
    return ExtraTreesRegressor(n_estimators=trees, min_samples_leaf=leaf, max_features=0.8,
                               n_jobs=-1, random_state=SEED)


def gbm():
    return lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63,
                             min_child_samples=20, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, random_state=SEED, verbose=-1)


# ----------------------------------------------------------------------------- selection
def pareto_mask(v: np.ndarray) -> np.ndarray:
    keep = np.ones(len(v), bool)
    for i in range(len(v)):
        dom = np.all(v <= v[i], axis=1) & np.any(v < v[i], axis=1)
        if dom.any():
            keep[i] = False
    return keep


def utopia_pick(v: np.ndarray) -> int:
    idx = np.where(pareto_mask(v))[0]
    c = v[idx]
    lo, hi = c.min(0), c.max(0)
    span = np.where(hi - lo == 0, 1.0, hi - lo)
    return int(idx[np.argmin(np.linalg.norm((c - lo) / span, axis=1))])


def utopia_distance(actual: np.ndarray) -> np.ndarray:
    """Real normalised distance of every strategy to the ideal point, using
    the same normalisation as the selection rule (range over the real Pareto
    front)."""
    m = pareto_mask(actual)
    lo, hi = actual[m].min(0), actual[m].max(0)
    span = np.where(hi - lo == 0, 1.0, hi - lo)
    return np.linalg.norm((actual - lo) / span, axis=1)


def evaluate_picks(test: pd.DataFrame, pred: np.ndarray, strategies: list[tuple]) -> dict:
    test = test.assign(_p0=pred[:, 0], _p1=pred[:, 1], _p2=pred[:, 2])
    rows, fixed, hosts = [], [], []
    for _, g in test.groupby("ctx_id", sort=False):
        if len(g) != len(strategies):
            continue
        hosts.append(g["image_hash"].iloc[0])
        g = g.set_index(["method", "alpha"]).loc[strategies]
        actual = g[OBJECTIVES].to_numpy(float)
        mask = pareto_mask(actual)
        dist = utopia_distance(actual)
        oracle = int(np.argmin(np.where(mask, dist, np.inf)))
        pick = utopia_pick(g[["_p0", "_p1", "_p2"]].to_numpy(float))
        rows.append((mask[pick], pick == oracle, dist[pick] - dist[oracle], pick))
        fixed.append(np.stack([mask, dist - dist[oracle]], 1))
    r = np.array(rows, dtype=float)
    f = np.array(fixed)  # contexts x strategies x 2
    fixed_df = pd.DataFrame({
        "method": [s[0] for s in strategies], "alpha": [s[1] for s in strategies],
        "pareto_hit": f[:, :, 0].mean(0), "utopia_excess": f[:, :, 1].mean(0),
    })
    picks = pd.Series([strategies[int(p)] for p in r[:, 3]]).value_counts(normalize=True)
    return {
        "contexts": len(r), "pareto_hit": r[:, 0].mean(), "oracle_match": r[:, 1].mean(),
        "utopia_excess": r[:, 2].mean(), "fixed": fixed_df,
        "pick_share": {f"{k[0]} a{k[1]:g}": round(v, 4) for k, v in picks.items()},
        "per_context_excess": r[:, 2], "per_context_hit": r[:, 0],
        "fixed_per_context": f, "hosts": np.array(hosts),
    }


def within_context_spearman(test: pd.DataFrame, truth: np.ndarray, pred: np.ndarray) -> float:
    """Mean Spearman rank correlation between predicted and real values
    across the strategies of one context: what matters for the pick."""
    out = []
    for _, idx in test.groupby("ctx_id", sort=False).indices.items():
        if len(idx) < 3:
            continue
        a = pd.Series(truth[idx]).rank().to_numpy()
        b = pd.Series(pred[idx]).rank().to_numpy()
        if a.std() > 0 and b.std() > 0:
            out.append(np.corrcoef(a, b)[0, 1])
    return float(np.mean(out))


# ----------------------------------------------------------------------------- main
def main(data_dir: str, tag: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df, features, ber_cols = load(data_dir, tag)
    methods = sorted(df["method"].unique())
    alphas = sorted(df["alpha"].unique())
    strategies = [(m, a) for m in methods for a in alphas]
    groups = df["image_hash"].to_numpy()
    print(f"[{tag}] rows {len(df)}, contexts {df['ctx_id'].nunique()}, hosts {len(set(groups))}, "
          f"methods {methods}, attacks {len(ber_cols)}, features {len(features)}", flush=True)

    X_base = design(df, features, methods, extra=False)
    X_ext = design(df, features, methods, extra=True)
    Y = df[OBJECTIVES].to_numpy(float)
    B = df[ber_cols].to_numpy(float)

    n_folds = 5
    folds = list(GroupKFold(n_splits=n_folds).split(df, groups=groups))
    variants = ["baseline", "improved_et", "improved_gbm"] if lgb else ["baseline", "improved_et"]
    variants.append("centered_et")
    # Within-context centred log targets: the pick rule normalises each
    # objective by its range inside the context, so a factor shared by all
    # strategies of one context cancels; only relative differences matter.
    ctx_codes = df["ctx_id"].to_numpy()
    def centre(v):
        return v - pd.Series(v).groupby(ctx_codes).transform("mean").to_numpy()
    logmse_c, logtime_c = centre(np.log(Y[:, 0])), centre(np.log(np.maximum(Y[:, 2], 1e-6)))
    preds = {v: np.zeros_like(Y) for v in variants}
    t0 = time.time()
    for k, (tr, te) in enumerate(folds, 1):
        # baseline: current design
        m = et().fit(X_base[tr], Y[tr])
        preds["baseline"][te] = m.predict(X_base[te])
        c = np.zeros((len(te), 3))
        c[:, 0] = np.exp(et().fit(X_ext[tr], logmse_c[tr]).predict(X_ext[te]))
        c[:, 1] = np.clip(et().fit(X_ext[tr], B[tr]).predict(X_ext[te]), 0, 1).mean(1)
        c[:, 2] = np.exp(et().fit(X_ext[tr], logtime_c[tr]).predict(X_ext[te]))
        preds["centered_et"][te] = c
        for fam in [v for v in variants if v.startswith("improved")]:
            make = et if fam == "improved_et" else gbm
            p = np.zeros((len(te), 3))
            p[:, 0] = np.exp(make().fit(X_ext[tr], np.log(Y[tr, 0])).predict(X_ext[te]))
            if fam == "improved_et":
                # multi-output forest over all attacks at once (shares the trees)
                p[:, 1] = np.clip(et().fit(X_ext[tr], B[tr]).predict(X_ext[te]), 0, 1).mean(1)
            else:
                p[:, 1] = np.mean([np.clip(make().fit(X_ext[tr], B[tr, j]).predict(X_ext[te]), 0, 1)
                                   for j in range(B.shape[1])], axis=0)
            p[:, 2] = np.exp(make().fit(X_ext[tr], np.log(np.maximum(Y[tr, 2], 1e-6))).predict(X_ext[te]))
            preds[fam][te] = p
        print(f"  fold {k}/{n_folds} done ({time.time() - t0:.0f}s)", flush=True)

    # time noise ceiling: how much of the time variance is explained by
    # method x alpha x image size alone (group means on the full data)
    size = (df["host_width"].astype(str) + "x" + df["host_height"].astype(str)) if "host_width" in df else df["ctx_id"]
    cell_mean = df.groupby([df["method"], df["alpha"], size])["embedding_time_seconds"].transform("mean")
    time_cell_r2 = r2_score(Y[:, 2], cell_mean)

    report = {"tag": tag, "rows": len(df), "contexts": int(df["ctx_id"].nunique()),
              "hosts": int(len(set(groups))), "methods": methods, "alphas": alphas,
              "folds": n_folds, "time_r2_of_method_alpha_size_cell_means_in_sample": time_cell_r2,
              "variants": {}}
    fixed_tables = {}
    for v in variants:
        if v == "centered_et":
            r2, r2_log = {}, {"log_clean_mse_centred": float(r2_score(logmse_c, np.log(preds[v][:, 0]))),
                              "log_time_centred": float(r2_score(logtime_c, np.log(preds[v][:, 2])))}
        r2 = r2 if v == "centered_et" else {o: float(r2_score(Y[:, i], preds[v][:, i])) for i, o in enumerate(OBJECTIVES)}
        r2_log = r2_log if v == "centered_et" else {"log_clean_mse": float(r2_score(np.log(Y[:, 0]), np.log(np.maximum(preds[v][:, 0], 1e-9)))),
                  "log_time": float(r2_score(np.log(Y[:, 2]), np.log(np.maximum(preds[v][:, 2], 1e-9))))}
        rho = {o: within_context_spearman(df, Y[:, i], preds[v][:, i]) for i, o in enumerate(OBJECTIVES)}
        rec = evaluate_picks(df, preds[v], strategies)
        fixed_tables[v] = rec.pop("fixed")
        excess = rec.pop("per_context_excess")
        hit = rec.pop("per_context_hit")
        fpc = rec.pop("fixed_per_context")
        hosts = rec.pop("hosts")
        # paired comparison with the best fixed strategy (by utopia excess),
        # bootstrap over hosts (2 contexts share a host)
        fixed_ue = fpc[:, :, 1].mean(0)
        b = int(np.argmin(fixed_ue))
        d_ue = excess - fpc[:, b, 1]
        d_hit = hit - fpc[:, b, 0]
        uh, inv = np.unique(hosts, return_inverse=True)
        rng = np.random.default_rng(SEED)
        boot_ue, boot_hit = [], []
        for _ in range(2000):
            pick = rng.integers(0, len(uh), len(uh))
            w = np.bincount(pick, minlength=len(uh))[inv]
            boot_ue.append((w * d_ue).sum() / w.sum())
            boot_hit.append((w * d_hit).sum() / w.sum())
        paired = {"vs": f"{strategies[b][0]} a{strategies[b][1]:g}",
                  "utopia_excess_diff": float(d_ue.mean()),
                  "utopia_excess_diff_ci95": [float(np.percentile(boot_ue, q)) for q in (2.5, 97.5)],
                  "pareto_hit_diff": float(d_hit.mean()),
                  "pareto_hit_diff_ci95": [float(np.percentile(boot_hit, q)) for q in (2.5, 97.5)],
                  "contexts_better": int((d_ue < -1e-12).sum()), "contexts_worse": int((d_ue > 1e-12).sum())}
        report["variants"][v] = {"r2": r2, "r2_log": r2_log, "within_context_spearman": rho, **rec, "paired_vs_best_fixed": paired,
                                 "utopia_excess_ci95": [float(np.percentile(
                                     [np.random.default_rng(i).choice(excess, len(excess)).mean() for i in range(1000)], q))
                                     for q in (2.5, 97.5)]}
    fx = fixed_tables["baseline"].sort_values("utopia_excess").reset_index(drop=True)
    fx.to_csv(out / f"{tag}_fixed_strategies.csv", index=False)
    report["best_fixed_by_utopia_excess"] = fx.iloc[0].to_dict()
    report["best_fixed_by_pareto_hit"] = fx.sort_values("pareto_hit", ascending=False).iloc[0].to_dict()
    (out / f"{tag}_report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(json.dumps(report, indent=2, default=float))
    print(fx.head(8).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "research/stronger_models/results")
