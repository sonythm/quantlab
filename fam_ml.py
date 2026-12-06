"""ML cross-sectional discovery: LightGBM learns which price/volume features predict next-week relative return.
Strictly walk-forward: for each test year Y the model is trained only on dates < Y-10 trading days (embargo for the
5-day target). Every prediction is out-of-sample at the time it is made. Trials are few and pre-declared (n, hold) to keep
the multiple-testing penalty small. Same gates as every other family (OOS Sharpe, deflated Sharpe, benchmark excess)."""
from __future__ import annotations
import itertools, sys
import numpy as np, pandas as pd, lightgbm as lgb
import fam_daily as FD, ql

C, O = FD.Cs, FD.Os
V = pd.read_parquet("data/daily.parquet").pivot(index="date", columns="sym", values="v").reindex(C.index)[FD.STK]
H_ = 5


def feats() -> dict[str, pd.DataFrame]:
    r = C.pct_change()
    f = {}
    for L in (5, 10, 21, 63, 126, 252):
        f[f"mom{L}"] = C / C.shift(L) - 1
    f["mom_12_1"] = C.shift(21) / C.shift(252) - 1
    for L in (10, 21, 63):
        f[f"vol{L}"] = r.rolling(L).std()
    f["gap5"] = (O / C.shift(1) - 1).rolling(5).mean()
    f["intra5"] = (C / O - 1).rolling(5).mean()
    f["hi252"] = C / C.rolling(252, min_periods=126).max() - 1
    f["lo252"] = C / C.rolling(252, min_periods=126).min() - 1
    dv = (C * V)
    f["dvol_ratio"] = dv.rolling(5).mean() / dv.rolling(63).mean()
    f["liq"] = np.log(dv.rolling(63).median())
    out = {}
    for k, v in f.items():                      # cross-sectional rank: removes market level, keeps ordering
        out[k] = v.where(FD.alive).rank(axis=1, pct=True) - 0.5
    mkt = r.mean(axis=1)
    out["mkt21"] = pd.DataFrame(np.repeat(mkt.rolling(21).mean().values[:, None], C.shape[1], 1), index=C.index, columns=C.columns)
    return out


def target() -> pd.DataFrame:
    fwd = O.shift(-(1 + H_)) / O.shift(-1) - 1  # open t+1 -> open t+6: what a trader acting on signal at close t earns
    return fwd.where(FD.alive).rank(axis=1, pct=True) - 0.5


def predict(first_test_year=2019, params=None) -> pd.DataFrame:
    F, y = feats(), target()
    names = list(F)
    idx = C.index
    tidx = [d for d in idx[::H_]]                # one sample per week: reduces overlap
    def stack(dates):
        X = np.column_stack([F[n].loc[dates].values.ravel() for n in names])
        Y = y.loc[dates].values.ravel()
        return X, Y
    P = pd.DataFrame(np.nan, index=idx, columns=C.columns)
    p = dict(objective="regression", learning_rate=0.03, num_leaves=15, min_data_in_leaf=500, feature_fraction=0.8,
             bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=7)
    p.update(params or {})
    for yr in range(first_test_year, idx[-1].year + 1):
        test = [d for d in idx if d.year == yr]
        cut = idx[idx < pd.Timestamp(f"{yr}-01-01")]
        if len(cut) < 700:
            continue
        train = [d for d in tidx if d <= cut[-(H_ * 2)]]
        X, Y = stack(train)
        m = ~np.isnan(Y) & ~np.isnan(X).any(axis=1)
        mdl = lgb.train(p, lgb.Dataset(X[m], Y[m]), num_boost_round=300)
        for d in test:
            x = np.column_stack([F[n].loc[d].values for n in names])
            ok = ~np.isnan(x).any(axis=1)
            P.loc[d, C.columns[ok]] = mdl.predict(x[ok])
        print("trained", yr, int(m.sum()), flush=True)
    return P


def fam_ml(P):
    runs = {}
    idx = C.index
    for n, hold in itertools.product([10, 20], [5, 10]):
        W = FD.topn_weights(P, n, set(idx[::hold]))
        runs[(n, hold)] = FD.run_weights(W)
    return ql.evaluate_family("ml_lgbm_weekly", runs, FD.SP, bench=FD._bench(), min_oos_obs=200)


if __name__ == "__main__":
    P = predict()
    P.to_parquet("results/ml_pred.parquet")
    print(ql.show(fam_ml(P)), flush=True)
