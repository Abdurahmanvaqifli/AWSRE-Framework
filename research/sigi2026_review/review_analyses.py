"""Analyses requested by the SIGI 2026 reviewers (3-method AWSRE data).

Input: the compact export of the 3-method run (see research/stronger_models):
    DATA_DIR/three_contexts_part*.csv.gz   one row per (host, watermark) context
    DATA_DIR/three_strategies_part*.csv.gz one row per context x method x alpha
and the frozen test-host list (split_manifest.csv in this folder).

It re-runs the published strategy-performance model (Extra-Trees, 350 trees,
min_samples_leaf=2, max_features=0.8, seed 2026) with the weight-free
Pareto + ideal-point rule (Eq. 1) and reports, on the 320 test contexts:
  * Pareto hit rate / utopia excess / PSNR / mean BER of every fixed strategy
  * the same for AWSRE trained on three feature sets (strategy only,
    host + strategy, host + watermark + strategy)
  * hit rates under alternative evaluations (MSE+BER only; time ties within
    a method)
  * Wilcoxon signed-rank tests on the 160 host-level means of paired
    differences, Holm-corrected over all 16 tests, with host bootstrap CIs
  * regret on missed contexts and a PSNR-constrained selection rule.

Usage: python review_analyses.py DATA_DIR
"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import ExtraTreesRegressor

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
DATA = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
SEED = 2026
HOST = ["host_width", "host_height", "host_resolution", "host_aspect_ratio", "host_brightness",
        "host_contrast", "host_entropy", "host_edge_density", "host_texture_variance",
        "host_frequency_energy", "host_high_frequency_ratio", "host_dynamic_range", "host_noise_level",
        "host_gradient_complexity", "host_histogram_uniformity", "host_smooth_area_ratio",
        "host_image_complexity_score"]
WM = ["watermark_density", "watermark_entropy", "watermark_edge_complexity",
      "watermark_connected_components", "watermark_compactness", "watermark_fill_ratio",
      "watermark_symmetry_score", "watermark_stroke_complexity", "watermark_structural_complexity",
      "watermark_complexity_score"]
STRAT = ["alpha", "m_DCT", "m_DCT-SVD", "m_DWT"]
Y = ["clean_mse", "mber", "embedding_time_seconds"]


def pareto_mask(X):
    keep = np.ones(len(X), bool)
    for i in range(len(X)):
        dom = (X <= X[i]).all(1) & (X < X[i]).any(1)
        dom[i] = False
        keep[i] = not dom.any()
    return keep


def ideal_point_pick(P):
    """Eq. (1): Pareto filter, min-max normalise over the Pareto set
    (zero range -> 1), smallest Euclidean norm; ties -> first in order."""
    idx = np.where(pareto_mask(P))[0]
    c = P[idx]; lo = c.min(0); r = c.max(0) - lo; r[r == 0] = 1.0
    return int(idx[np.argmin(np.linalg.norm((c - lo) / r, axis=1))])


def load():
    C = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(str(DATA / "three_contexts_part*.csv.gz"))))
    S = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(str(DATA / "three_strategies_part*.csv.gz"))))
    M = pd.read_csv(HERE / "split_manifest.csv")
    C["host_id"] = C.dataset + "::" + C.image_hash
    test = set(M[M.split == "test"].host_id)
    S["mber"] = S[[c for c in S.columns if c.startswith("ber__")]].mean(axis=1)
    S = S.merge(C[["ctx_id", "host_id"] + HOST + WM], on="ctx_id").sort_values(["ctx_id", "method", "alpha"])
    S["test"] = S.host_id.isin(test)
    S["strat"] = S.method + "_a" + S.alpha.astype(str)
    for m in ["DCT", "DCT-SVD", "DWT"]:
        S["m_" + m] = (S.method == m).astype(float)
    return S.reset_index(drop=True)


def per_context(S):
    on, on2, onm, ue = [], [], [], []
    tm = S.groupby("method").embedding_time_seconds.transform("median").values
    for _, g in S.groupby("ctx_id", sort=False):
        X = g[Y].values; P = pareto_mask(X)
        lo = X.min(0); r = X.max(0) - lo; r[r == 0] = 1
        d = np.linalg.norm((X - lo) / r, axis=1)  # normalised over all strategies
        on += list(P); ue += list(d - d[P].min())
        on2 += list(pareto_mask(X[:, :2]))
        Xm = X.copy(); Xm[:, 2] = tm[g.index]; onm += list(pareto_mask(Xm))
    S["onP"], S["onP2"], S["onPm"], S["ue"] = on, on2, onm, ue
    return S


def main():
    S = per_context(load())
    tr, te = S[~S.test], S[S.test].copy()
    res = {}
    fixed = te.groupby("strat").agg(hit=("onP", "mean"), hit_mse_ber=("onP2", "mean"),
                                   hit_method_time=("onPm", "mean"), utopia_excess=("ue", "mean"),
                                   psnr=("clean_psnr", "mean"), mean_ber=("mber", "mean"),
                                   time_ms=("embedding_time_seconds", lambda x: 1000 * x.mean()))
    fixed["train_utopia_excess"] = tr.groupby("strat").ue.mean()
    fixed.round(5).to_csv(OUT / "fixed_strategies_test.csv")
    picks = {}
    for name, feats in [("strategy", STRAT), ("host+strategy", HOST + STRAT), ("full", HOST + WM + STRAT)]:
        m = ExtraTreesRegressor(n_estimators=350, min_samples_leaf=2, max_features=0.8,
                                random_state=SEED, n_jobs=-1).fit(tr[feats], tr[Y])
        te[["p0", "p1", "p2"]] = m.predict(te[feats])
        rows = []
        for cid, g in te.groupby("ctx_id", sort=False):
            i = ideal_point_pick(g[["p0", "p1", "p2"]].values); s = g.iloc[i]
            A = g[Y].values; am = g.onP.values; lo = A.min(0); r = A.max(0) - lo; r[r == 0] = 1
            regret = np.min(np.linalg.norm((A[am] - lo) / r - (A[i] - lo) / r, axis=1))
            row = dict(ctx_id=cid, host_id=s.host_id, strat=s.strat, hit=s.onP, hit2=s.onP2, hitm=s.onPm,
                       ue=s.ue, psnr=s.clean_psnr, ber=s.mber, regret=regret)
            if name == "full":
                j = ideal_point_pick(g[["p0", "p1"]].values); row["timefree_pick"] = g.iloc[j].strat
                ppsnr = 10 * np.log10(255.0 ** 2 / np.maximum(g.p0.values, 1e-9))
                for T in (40, 42, 45):
                    ok = np.where(ppsnr >= T)[0]
                    k = ok[np.argmin(g.p1.values[ok])] if len(ok) else int(np.argmax(ppsnr))
                    row.update({f"c{T}_strat": g.iloc[k].strat, f"c{T}_psnr": g.iloc[k].clean_psnr,
                                f"c{T}_ber": g.iloc[k].mber, f"c{T}_hit": g.iloc[k].onP})
            rows.append(row)
        E = pd.DataFrame(rows); picks[name] = E
        E.to_csv(OUT / f"awsre_{name}_test_choices.csv", index=False)
        res[name] = dict(hit=E.hit.mean(), hit_mse_ber=E.hit2.mean(), hit_method_time=E.hitm.mean(),
                         utopia_excess=E.ue.mean(), psnr=E.psnr.mean(), mean_ber=E.ber.mean(),
                         regret_mean=E.regret.mean(), misses=int((~E.hit).sum()),
                         regret_on_misses=E.regret[~E.hit].mean(), top_picks=E.strat.value_counts().head(5).to_dict())
    E = picks["full"]
    res["full"]["timefree_picks"] = E.timefree_pick.value_counts().to_dict()
    for T in (40, 42, 45):
        res[f"psnr_constraint_{T}"] = dict(psnr=E[f"c{T}_psnr"].mean(), mean_ber=E[f"c{T}_ber"].mean(),
                                          met=(E[f"c{T}_psnr"] >= T).mean(), hit=E[f"c{T}_hit"].mean(),
                                          picks=E[f"c{T}_strat"].value_counts().head(5).to_dict())
        res[f"psnr_constraint_{T}"]["fixed_share_meeting"] = te.groupby("strat").clean_psnr.apply(lambda x: (x >= T).mean()).round(3).to_dict()
    tests = []
    A = E.set_index("ctx_id")
    for base in ["DCT_a15", "DWT_a25", "DCT-SVD_a25", "DWT_a15"]:
        B = te[te.strat == base].set_index("ctx_id").loc[A.index]
        d = pd.DataFrame({"host": A.host_id, "hit": A.hit.astype(float) - B.onP.astype(float),
                          "psnr": A.psnr - B.clean_psnr, "ber": A.ber - B.mber, "ue": A.ue - B.ue})
        hv = d.groupby("host").mean()  # 160 host-level means (both watermarks of a host together)
        for col in ["hit", "psnr", "ber", "ue"]:
            x = hv[col].values
            p = wilcoxon(x).pvalue if np.any(x != 0) else 1.0
            rng = np.random.default_rng(SEED)
            bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(10000)]
            tests.append(dict(baseline=base, metric=col, mean_diff=x.mean(), ci_lo=np.percentile(bs, 2.5),
                              ci_hi=np.percentile(bs, 97.5), p=p))
    R = pd.DataFrame(tests); order = np.argsort(R.p.values); adj = np.empty(len(R)); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(R) - rank) * R.p.values[i]); adj[i] = min(1.0, run)
    R["holm_p"] = adj
    R.to_csv(OUT / "host_level_tests.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(res, indent=2, default=float))
    print(fixed.round(4)); print(json.dumps(res, indent=1, default=float)); print(R.round(5))


if __name__ == "__main__":
    main()
