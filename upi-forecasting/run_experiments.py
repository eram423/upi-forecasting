#!/usr/bin/env python3
"""
Forecasting monthly UPI transaction volume and value  (revised version)
=======================================================================
Reproduces every number, table and figure used in the paper (paper/).

    python run_experiments.py            # under a minute on 2 CPU cores
    python run_experiments.py --quick    # smoke test: fewer bootstrap paths, 2 origins

What it does
------------
 1. Loads and checks data/upi_monthly_cleaned.csv (NPCI UPI product statistics).
 2. EDA figures: levels, and histograms of month-on-month growth.
 3. Over-fitting experiment: polynomial *trend* models (degree 1-8) on the time index, raw vs log target.
 4. Main comparison on the FINAL window (train Jan 2018-Oct 2025, test Nov 2025-Oct 2026) and six
    EARLIER rolling origins (test windows ending Oct 2023 ... Apr 2026). For every window:
      * Linear, Polynomial, Ridge, Lasso, each on the raw and the log target, plus persistence and drift;
      * ALL choices (hyper-parameters, polynomial feature set and degree) are made by forward-chaining
        cross-validation on the training months of that window only; the test months are used once, for scoring;
      * CV MAPE is reported as mean and sd over folds;
      * 90% prediction intervals by residual bootstrap of the 12-month recursive forecast
        (residual pool = centred out-of-fold one-step errors from the same CV folds).
 5. Error by calendar month (one-step-ahead errors over the four annual windows, Nov 2022 - Oct 2026).
 6. Refits on all data (re-tuned by CV) and forecasts Nov 2026 - Oct 2027 with 90% intervals (scenarios).
 7. Writes results/results.json, results/tables/*.csv and results/figures/*.png.
"""

import argparse
import json
import platform
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import sklearn

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ------------------------------------------------------------------ configuration
SEED = 42                    # only the bootstrap is random; everything else is deterministic
START_DATE = "2018-01-01"    # modelling starts after the 2016-17 launch phase
TEST_MONTHS = 12
FORECAST_MONTHS = 12
BANK_TREND_WINDOW = 24       # months used to estimate the slope of the bank count
MAX_CV_SPLITS = 5            # expanding-window folds, each validated on 12 months
CV_MIN_TRAIN = 24            # a window with n training rows uses min(5, (n - 24) // 12) folds
MAX_TREND_DEGREE = 8
BOOT_B = 1000                # bootstrap paths
PI_LEVEL = 0.90

# last TRAINING month of each rolling origin; the test window is the following 12 months
ORIGINS = ["2022-10-01", "2023-04-01", "2023-10-01", "2024-04-01", "2024-10-01", "2025-04-01", "2025-10-01"]
MAIN_ORIGIN = "2025-10-01"                       # = the final window used in the paper
ANNUAL_ORIGINS = [o for o in ORIGINS if o.endswith("-10-01")]   # non-overlapping windows (error by month)

TARGETS = {
    "volume_mn": {"name": "Volume", "short": "volume", "unit": "million transactions", "plot_div": 1000.0,
                  "plot_unit": "billion"},
    "value_cr": {"name": "Value", "short": "value", "unit": "Rs crore", "plot_div": 1e5,
                 "plot_unit": "Rs lakh crore"},
}
SPACES = ("raw", "log")

ALL_FEATURES = [
    "lag_1", "lag_2", "lag_3", "lag_6", "lag_12",
    "roll_mean_3", "roll_mean_6", "roll_mean_12",
    "growth_lag_1", "banks_lag_1",
    "year", "month", "quarter", "days_in_month", "month_sin", "month_cos",
]
# candidate inputs of the Polynomial model; the set and the degree are chosen by training-period CV only
POLY_SETS = {
    "lag_1+lag_12": ("lag_1", "lag_12"),
    "lag_1+lag_12+banks": ("lag_1", "lag_12", "banks_lag_1"),
    "lag_1+lag_12+roll_12": ("lag_1", "lag_12", "roll_mean_12"),
    "lag_1+roll_3+banks": ("lag_1", "roll_mean_3", "banks_lag_1"),
}
POLY_SET_IDX = {k: tuple(ALL_FEATURES.index(f) for f in v) for k, v in POLY_SETS.items()}
MODEL_NAMES = ["Linear", "Polynomial", "Ridge", "Lasso"]
COLORS = {"raw": "#d95f02", "log": "#1b9e77"}
MODEL_COLORS = {"Linear": "#1f77b4", "Polynomial": "#ff7f0e", "Ridge": "#2ca02c", "Lasso": "#d62728"}
MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ------------------------------------------------------------------ helpers
def to_space(x, space):
    return np.log(x) if space == "log" else x


def from_space(x, space):
    return np.exp(np.clip(x, None, 50)) if space == "log" else x


def load_data(path):
    df = pd.read_csv(path, parse_dates=["date"])[["date", "banks", "volume_mn", "value_cr"]]
    df = df.sort_values("date").reset_index(drop=True)
    checks = {
        "rows": int(len(df)),
        "first_month": df["date"].min().strftime("%Y-%m"),
        "last_month": df["date"].max().strftime("%Y-%m"),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_months": int(df["date"].duplicated().sum()),
        "all_month_starts": bool((df["date"].dt.day == 1).all()),
        "continuous_months": bool((df["date"].diff().dropna().dt.days.between(28, 31)).all()),
        "zero_volume_months": int((df["volume_mn"] == 0).sum()),
        "months_banks_decreased": int((df["banks"].diff().dropna() < 0).sum()),
    }
    assert checks["missing_cells"] == 0 and checks["duplicate_months"] == 0 and checks["continuous_months"]
    return df, checks


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    e = y_true - y_pred
    return {
        "MAPE": float(np.mean(np.abs(e) / np.abs(y_true)) * 100),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "sMAPE": float(np.mean(2 * np.abs(e) / (np.abs(y_true) + np.abs(y_pred))) * 100),
    }


def make_features(df, target, space):
    """Lag / rolling / calendar features for month t built only from months <= t-1."""
    d = df[["date", "banks", target]].copy()
    ys = to_space(d[target].where(d[target] > 0), space)      # zeros (pre-launch) -> NaN
    bs = to_space(d["banks"].astype(float), space)
    d["y_s"] = ys
    for k in (1, 2, 3, 6, 12):
        d[f"lag_{k}"] = ys.shift(k)
    for w in (3, 6, 12):
        d[f"roll_mean_{w}"] = ys.shift(1).rolling(w).mean()
    d["growth_lag_1"] = (ys.shift(1) - ys.shift(2)) if space == "log" else (ys.shift(1) / ys.shift(2) - 1)
    d["banks_lag_1"] = bs.shift(1)
    d["year"] = d["date"].dt.year
    d["month"] = d["date"].dt.month
    d["quarter"] = d["date"].dt.quarter
    d["days_in_month"] = d["date"].dt.days_in_month
    d["month_sin"] = np.sin(2 * np.pi * d["month"] / 12)
    d["month_cos"] = np.cos(2 * np.pi * d["month"] / 12)
    return d.replace([np.inf, -np.inf], np.nan)


def usable(feat):
    return feat[feat["date"] >= START_DATE].dropna(subset=ALL_FEATURES + ["y_s"]).reset_index(drop=True)


def n_splits_for(n_train):
    return int(min(MAX_CV_SPLITS, (n_train - CV_MIN_TRAIN) // 12))


def mape_scorer(space):
    def f(y_true, y_pred):
        a, p = from_space(np.asarray(y_true), space), from_space(np.asarray(y_pred), space)
        return float(np.mean(np.abs(a - p) / np.abs(a)) * 100)
    return make_scorer(f, greater_is_better=False)


class ColSelect(BaseEstimator, TransformerMixin):
    """Selects columns by position, so the feature set can be a cross-validated hyper-parameter."""

    def __init__(self, cols=None):
        self.cols = cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X)
        return X if self.cols is None else X[:, list(self.cols)]


def model_specs():
    all_idx = tuple(range(len(ALL_FEATURES)))

    def wrap(steps):
        return TransformedTargetRegressor(regressor=Pipeline(steps), transformer=StandardScaler())

    def lin(model):
        return wrap([("sel", ColSelect(all_idx)), ("scaler", StandardScaler()), ("model", model)])

    return {
        "Linear": dict(est=lin(LinearRegression()), grid={}),
        "Polynomial": dict(
            est=wrap([("sel", ColSelect(POLY_SET_IDX["lag_1+lag_12"])), ("scaler", StandardScaler()),
                      ("poly", PolynomialFeatures(include_bias=False)), ("scaler2", StandardScaler()),
                      ("model", LinearRegression())]),
            grid={"regressor__sel__cols": list(POLY_SET_IDX.values()), "regressor__poly__degree": [2, 3]}),
        "Ridge": dict(est=lin(Ridge()), grid={"regressor__model__alpha": np.logspace(-3, 3, 25)}),
        "Lasso": dict(est=lin(Lasso(max_iter=200000)), grid={"regressor__model__alpha": np.logspace(-4, 0, 25)}),
    }


def describe_params(best_params):
    out = {}
    for k, v in best_params.items():
        key = k.split("__")[-1]
        if key == "cols":
            name = next(n for n, idx in POLY_SET_IDX.items() if tuple(idx) == tuple(v))
            out["feature_set"] = name
        else:
            out[key] = float(v)
    return out


def forecast_banks(hist, n_future):
    """Future bank count: last observed value + slope of a line fitted to the last 24 months."""
    h = hist.tail(BANK_TREND_WINDOW)
    slope = LinearRegression().fit(np.arange(len(h)).reshape(-1, 1), h["banks"].values).coef_[0]
    return h["banks"].iloc[-1] + slope * np.arange(1, n_future + 1)


def recursive_forecast_reference(model, hist, target, space, future_dates, future_banks):
    """Slow reference implementation (rebuilds the pandas features at every step); used as a self-check."""
    d = hist[["date", "banks", target]].copy()
    out = []
    for dt, b in zip(future_dates, future_banks):
        d = pd.concat([d, pd.DataFrame({"date": [dt], "banks": [b], target: [np.nan]})], ignore_index=True)
        row = make_features(d, target, space).iloc[[-1]][ALL_FEATURES].to_numpy()
        p = float(from_space(model.predict(row)[0], space))
        d.loc[d.index[-1], target] = p
        out.append(p)
    return np.array(out)


def simulate_paths(model, hist, target, space, future_dates, future_banks, ratios=None, B=1, rng=None):
    """Vectorised recursive forecast. Predict t+1, feed it back, rebuild features, predict t+2, ...
    With ratios=None (B=1) this is the point forecast. With a pool of multiplicative residuals
    (actual / predicted, original scale) each path multiplies every step's prediction by a draw from the pool
    before feeding it back, so errors accumulate through the recursion (residual bootstrap)."""
    y_hist = hist[target].to_numpy(float)
    bank_all = np.concatenate([hist["banks"].to_numpy(float), np.asarray(future_banks, float)])
    n, h = len(y_hist), len(future_dates)
    Y = np.empty((B, n + h))
    Y[:, :n] = y_hist
    out = np.empty((B, h))
    for j, dt in enumerate(pd.DatetimeIndex(future_dates)):
        t = n + j
        last = Y[:, t - 13:t]
        last = np.where(last > 0, last, np.nan)
        ys = np.log(last) if space == "log" else last
        cols = {f"lag_{k}": ys[:, -k] for k in (1, 2, 3, 6, 12)}
        for w in (3, 6, 12):
            cols[f"roll_mean_{w}"] = ys[:, -w:].mean(axis=1)
        cols["growth_lag_1"] = (ys[:, -1] - ys[:, -2]) if space == "log" else (ys[:, -1] / ys[:, -2] - 1)
        b = bank_all[t - 1]
        cols["banks_lag_1"] = np.full(B, np.log(b) if space == "log" else b)
        cal = {"year": dt.year, "month": dt.month, "quarter": dt.quarter, "days_in_month": dt.days_in_month,
               "month_sin": np.sin(2 * np.pi * dt.month / 12), "month_cos": np.cos(2 * np.pi * dt.month / 12)}
        for k, v in cal.items():
            cols[k] = np.full(B, float(v))
        X = np.column_stack([cols[f] for f in ALL_FEATURES])
        p = np.asarray(from_space(model.predict(X), space), float)
        # numerical guard only: a diverging model (e.g. a high-order polynomial) is kept within 0.01x-100x of the
        # last observed value so that the next step's features stay finite; this never binds for sensible forecasts
        p = np.clip(np.nan_to_num(p, nan=y_hist[-1], posinf=1e2 * y_hist[-1], neginf=1e-2 * y_hist[-1]),
                    1e-2 * y_hist[-1], 1e2 * y_hist[-1])
        if ratios is not None:
            p = p * rng.choice(ratios, size=B)
        Y[:, t] = p
        out[:, j] = p
    return out


def oof_ratios(est, params, train, space, cv):
    """Out-of-fold one-step errors as multiplicative ratios actual/predicted (original scale)."""
    X, y = train[ALL_FEATURES].to_numpy(), train["y_s"].to_numpy()
    r = []
    for tr, va in cv.split(X):
        m = clone(est).set_params(**params).fit(X[tr], y[tr])
        a, p = from_space(y[va], space), from_space(m.predict(X[va]), space)
        ok = p > 0
        r.extend((a[ok] / p[ok]).tolist())
    r = np.array(r)
    return r / r.mean(), float(r.mean())        # centred, as in any residual bootstrap; the raw mean is the bias


def tune(spec, train, space, n_splits):
    cv = TimeSeriesSplit(n_splits=n_splits, test_size=12)
    gs = GridSearchCV(spec["est"], spec["grid"], cv=cv, scoring=mape_scorer(space), n_jobs=1, error_score=-1e6)
    gs.fit(train[ALL_FEATURES].to_numpy(), train["y_s"].to_numpy())
    i = gs.best_index_
    folds = np.array([-gs.cv_results_[f"split{k}_test_score"][i] for k in range(n_splits)])
    return gs, cv, float(folds.mean()), float(folds.std(ddof=1)) if len(folds) > 1 else float("nan"), folds.tolist()


def rng_for(*keys):
    return np.random.default_rng([SEED, *keys])


# ------------------------------------------------------------------ one rolling window
def run_window(df, target, origin, boot_b, t_idx, o_idx, detail=False):
    origin = pd.Timestamp(origin)
    orig = df.set_index("date")[target]
    out = {"origin": origin.strftime("%Y-%m"), "models": {}, "baselines": {}}
    preds = []          # long-format predictions
    test_dates = None
    for s_idx, space in enumerate(SPACES):
        feat = make_features(df, target, space)
        data = usable(feat)
        train = data[data["date"] <= origin].reset_index(drop=True)
        test = data[(data["date"] > origin)].iloc[:TEST_MONTHS].reset_index(drop=True)
        assert len(test) == TEST_MONTHS
        test_dates = test["date"]
        n_sp = n_splits_for(len(train))
        out.update({"n_train": int(len(train)), "n_test": int(len(test)), "cv_splits": n_sp,
                    "train_range": [train["date"].min().strftime("%Y-%m"), train["date"].max().strftime("%Y-%m")],
                    "test_range": [test["date"].min().strftime("%Y-%m"), test["date"].max().strftime("%Y-%m")]})
        y_test = orig.loc[test["date"]].values
        hist = df[df["date"] <= origin]
        fut_banks = forecast_banks(hist, TEST_MONTHS)
        for m_idx, (name, spec) in enumerate(model_specs().items()):
            gs, cv, cv_mean, cv_sd, folds = tune(spec, train, space, n_sp)
            best = gs.best_estimator_
            p_one = from_space(best.predict(test[ALL_FEATURES].to_numpy()), space)
            p_rec = simulate_paths(best, hist, target, space, test["date"], fut_banks)[0]
            ratios, ratio_bias = oof_ratios(spec["est"], gs.best_params_, train, space, cv)
            paths = simulate_paths(best, hist, target, space, test["date"], fut_banks, ratios, boot_b,
                                   rng_for(t_idx, o_idx, s_idx, m_idx))
            lo, hi = np.quantile(paths, [(1 - PI_LEVEL) / 2, 1 - (1 - PI_LEVEL) / 2], axis=0)
            entry = {"params": describe_params(gs.best_params_), "cv_MAPE": cv_mean, "cv_MAPE_sd": cv_sd,
                     "cv_fold_MAPE": folds,
                     "onestep": metrics(y_test, p_one), "recursive": metrics(y_test, p_rec),
                     "pi_coverage": float(np.mean((y_test >= lo) & (y_test <= hi))),
                     "pi_width_pct": float(np.mean((hi - lo) / y_test) * 100),
                     "n_oof_residuals": int(len(ratios)),
                     "oof_ratio_mean": ratio_bias}
            if detail:
                coefs = None
                if name in ("Linear", "Ridge", "Lasso"):
                    coefs = best.regressor_.named_steps["model"].coef_
                    entry["coef"] = {f: float(c) for f, c in zip(ALL_FEATURES, coefs)}
                if name == "Lasso":
                    entry["lasso_kept"] = [f for f, c in zip(ALL_FEATURES, coefs) if c != 0]
                    entry["lasso_n_features"] = len(ALL_FEATURES)
            out["models"][f"{name}|{space}"] = entry
            for k, d in enumerate(test["date"]):
                preds.append({"origin": out["origin"], "date": d.strftime("%Y-%m"), "model": name, "space": space,
                              "actual": y_test[k], "onestep": p_one[k], "recursive": p_rec[k],
                              "pi_lo": lo[k], "pi_hi": hi[k], "horizon": k + 1})
    # baselines (original scale)
    prev = orig.shift(1).loc[test_dates].values
    drift_one = prev * (prev / orig.shift(13).loc[test_dates].values) ** (1 / 12)
    last = orig.loc[origin]
    h = np.arange(1, TEST_MONTHS + 1)
    drift_rec = last * (last / orig.shift(12).loc[origin]) ** (h / 12)
    pers_rec = np.repeat(last, TEST_MONTHS)
    y_test = orig.loc[test_dates].values
    for name, one, rec in [("Persistence", prev, pers_rec), ("Drift", drift_one, drift_rec)]:
        out["baselines"][name] = {"onestep": metrics(y_test, one), "recursive": metrics(y_test, rec)}
        for k, d in enumerate(test_dates):
            preds.append({"origin": out["origin"], "date": d.strftime("%Y-%m"), "model": name, "space": "-",
                          "actual": y_test[k], "onestep": one[k], "recursive": rec[k], "pi_lo": np.nan,
                          "pi_hi": np.nan, "horizon": k + 1})
    cvs = {k: v["cv_MAPE"] for k, v in out["models"].items()}
    out["selected_by_cv"] = min(cvs, key=cvs.get)
    out["best_per_space"] = {s: min((k for k in cvs if k.endswith(f"|{s}")), key=cvs.get).split("|")[0]
                             for s in SPACES}
    return target, out["origin"], out, pd.DataFrame(preds)


# ------------------------------------------------------------------ final forecast beyond the data
def run_forecast(df, target, boot_b, t_idx):
    out, rows = {}, {}
    fut_dates = pd.date_range(df["date"].max() + pd.offsets.MonthBegin(1), periods=FORECAST_MONTHS, freq="MS")
    fut_banks = forecast_banks(df, FORECAST_MONTHS)
    for s_idx, space in enumerate(SPACES):
        data = usable(make_features(df, target, space))
        n_sp = n_splits_for(len(data))
        for m_idx, (name, spec) in enumerate(model_specs().items()):
            gs, cv, cv_mean, cv_sd, _ = tune(spec, data, space, n_sp)
            best = gs.best_estimator_                      # GridSearchCV refits the best model on all rows
            point = simulate_paths(best, df, target, space, fut_dates, fut_banks)[0]
            ratios, ratio_bias = oof_ratios(spec["est"], gs.best_params_, data, space, cv)
            paths = simulate_paths(best, df, target, space, fut_dates, fut_banks, ratios, boot_b,
                                   rng_for(99, t_idx, s_idx, m_idx))
            lo, hi = np.quantile(paths, [(1 - PI_LEVEL) / 2, 1 - (1 - PI_LEVEL) / 2], axis=0)
            out[f"{name}|{space}"] = {"params": describe_params(gs.best_params_), "cv_MAPE": cv_mean,
                                      "cv_MAPE_sd": cv_sd, "point": point.tolist(), "lo": lo.tolist(),
                                      "hi": hi.tolist()}
            rows[(name, space)] = (point, lo, hi)
    fc = pd.DataFrame({"date": fut_dates.strftime("%Y-%m"), "banks_assumed": fut_banks})
    for (name, space), (p, lo, hi) in rows.items():
        fc[f"{name}_{space}"], fc[f"{name}_{space}_lo"], fc[f"{name}_{space}_hi"] = p, lo, hi
    out["_dates"] = [d.strftime("%Y-%m") for d in fut_dates]
    cvs = {k: v["cv_MAPE"] for k, v in out.items() if not k.startswith("_")}
    out["_selected_by_cv"] = min(cvs, key=cvs.get)
    # per model, the target space with the lower CV MAPE (rule fixed in advance)
    out["_space_by_cv"] = {n: min(SPACES, key=lambda s: out[f"{n}|{s}"]["cv_MAPE"]) for n in MODEL_NAMES}
    return target, out, fc


# ------------------------------------------------------------------ over-fitting experiment (time index only)
def trend_overfit_experiment(df, target):
    d = df[df["date"] >= START_DATE].reset_index(drop=True)
    d["t"] = np.arange(len(d))
    train, test = d.iloc[:-TEST_MONTHS], d.iloc[-TEST_MONTHS:]
    u_scale = float(train["t"].max())
    res, curves = {"raw": {}, "log": {}}, {}
    for space in SPACES:
        ytr = to_space(train[target].values, space)
        for deg in range(1, MAX_TREND_DEGREE + 1):
            pipe = Pipeline([("poly", PolynomialFeatures(deg, include_bias=False)), ("lr", LinearRegression())])
            Xtr, Xte = (train[["t"]] / u_scale).values, (test[["t"]] / u_scale).values
            pipe.fit(Xtr, ytr)
            ptr, pte = from_space(pipe.predict(Xtr), space), from_space(pipe.predict(Xte), space)
            res[space][deg] = {"train_MAPE": metrics(train[target], ptr)["MAPE"],
                               "test_MAPE": metrics(test[target], pte)["MAPE"]}
            curves[(space, deg)] = pte
    return res, curves, train, test


# ------------------------------------------------------------------ summaries
def rolling_summary(win_results, target):
    """Mean +/- sd of recursive and one-step MAPE across windows, ranks, and wins against baselines."""
    origins = [o for o in win_results[target]]
    names = [f"{n}|{s}" for s in SPACES for n in MODEL_NAMES] + ["Persistence", "Drift"]
    rec = pd.DataFrame({o: {k: (win_results[target][o]["models"][k]["recursive"]["MAPE"] if "|" in k
                                else win_results[target][o]["baselines"][k]["recursive"]["MAPE"]) for k in names}
                        for o in origins})
    one = pd.DataFrame({o: {k: (win_results[target][o]["models"][k]["onestep"]["MAPE"] if "|" in k
                                else win_results[target][o]["baselines"][k]["onestep"]["MAPE"]) for k in names}
                        for o in origins})
    cover = pd.DataFrame({o: {k: win_results[target][o]["models"][k]["pi_coverage"] for k in names if "|" in k}
                          for o in origins})
    ranks = rec.rank(axis=0)
    s = {}
    for k in names:
        s[k] = {"rec_mean": float(rec.loc[k].mean()), "rec_sd": float(rec.loc[k].std(ddof=1)),
                "rec_median": float(rec.loc[k].median()), "rec_max": float(rec.loc[k].max()),
                "one_mean": float(one.loc[k].mean()), "one_sd": float(one.loc[k].std(ddof=1)),
                "mean_rank": float(ranks.loc[k].mean()),
                "wins_vs_drift": int((rec.loc[k] < rec.loc["Drift"]).sum()) if k != "Drift" else None,
                "wins_vs_persistence": int((rec.loc[k] < rec.loc["Persistence"]).sum()) if k != "Persistence" else None,
                "best_in_windows": int((ranks.loc[k] == 1).sum()),
                "pi_coverage_mean": float(cover.loc[k].mean()) if k in cover.index else None}
    sel = {o: win_results[target][o]["selected_by_cv"] for o in origins}
    sel_rec = {o: float(rec.loc[sel[o], o]) for o in origins}
    best = {o: rec[o].drop(["Persistence", "Drift"]).idxmin() for o in origins}
    best_rec = {o: float(rec.loc[best[o], o]) for o in origins}
    return {"per_model": s, "rec_table": rec.to_dict(), "one_table": one.to_dict(),
            "selected_by_cv": sel, "selected_rec_mape": sel_rec, "selected_mean": float(np.mean(list(sel_rec.values()))),
            "best_model_in_hindsight": best, "best_rec_mape": best_rec,
            "n_windows": len(origins), "mean_rec_best_hindsight": float(np.mean(list(best_rec.values())))}, rec


def month_analysis(preds_by_target):
    """One-step-ahead error by calendar month over the four non-overlapping annual windows."""
    res, groups = {}, {}
    for t, p in preds_by_target.items():
        p = p[p["origin"].isin([o[:7] for o in ANNUAL_ORIGINS])].copy()
        p["ape"] = (p["actual"] - p["onestep"]).abs() / p["actual"] * 100
        p["spe"] = (p["onestep"] - p["actual"]) / p["actual"] * 100        # signed: + = over-forecast
        p["m"] = pd.to_datetime(p["date"]).dt.month
        raw = p[(p["space"].isin(["raw", "-"]))].copy()
        raw["label"] = raw["model"]
        tab_ape = raw.pivot_table(index="m", columns="label", values="ape", aggfunc="mean")
        tab_spe = raw.pivot_table(index="m", columns="label", values="spe", aggfunc="mean")
        cnt = raw[raw["model"] == "Linear"].groupby("m").size()
        res[t] = {"ape": {k: tab_ape[k].round(4).to_dict() for k in tab_ape.columns},
                  "signed": {k: tab_spe[k].round(4).to_dict() for k in tab_spe.columns},
                  "n_per_month": cnt.to_dict()}
        tab = tab_ape.join(tab_spe, rsuffix="_signed")
        tab.index = [MONTH_ABBR[m - 1] for m in tab.index]
        tab.insert(0, "n_obs", cnt.values)
        tab.to_csv(TAB_DIR / f"error_by_month_{TARGETS[t]['short']}.csv", index_label="month")
        lag = raw[raw["model"].isin(MODEL_NAMES)].copy()
        grp = {"festival_Oct_Nov": lag["m"].isin([10, 11]), "March": lag["m"] == 3, "February": lag["m"] == 2,
               "other": ~lag["m"].isin([10, 11, 3, 2])}
        groups[t] = {g: {"n": int(mask.sum()), "MAPE": float(lag.loc[mask, "ape"].mean()),
                         "mean_signed": float(lag.loc[mask, "spe"].mean())} for g, mask in grp.items()}
        pers = raw[raw["model"] == "Persistence"]
        groups[t]["persistence_MAPE_festival"] = float(pers.loc[pers["m"].isin([10, 11]), "ape"].mean())
        groups[t]["persistence_MAPE_other"] = float(pers.loc[~pers["m"].isin([10, 11, 3, 2]), "ape"].mean())
        d31 = lag["m"].isin([1, 3, 5, 7, 8, 10, 12])
        groups[t]["days31"] = {"MAPE": float(lag.loc[d31, "ape"].mean()), "mean_signed": float(lag.loc[d31, "spe"].mean())}
        groups[t]["days30"] = {"MAPE": float(lag.loc[lag["m"].isin([4, 6, 9, 11]), "ape"].mean()),
                               "mean_signed": float(lag.loc[lag["m"].isin([4, 6, 9, 11]), "spe"].mean())}
    return res, groups


# ------------------------------------------------------------------ figures
def set_style():
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "font.size": 8, "axes.titlesize": 8.5,
                         "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                         "axes.spines.right": False, "font.family": "DejaVu Sans"})


def fig_eda(df, path):
    d = df[df["date"] >= "2016-07-01"]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
    ax[0].semilogy(d["date"], d["volume_mn"], color="#1f77b4", lw=1.6)
    ax[0].set(title="(a) Volume (log scale)", ylabel="million transactions")
    ax[1].semilogy(d["date"], d["value_cr"], color="#2ca02c", lw=1.6)
    ax[1].set(title="(b) Value (log scale)", ylabel="Rs crore")
    ax[2].plot(df["date"], df["banks"], color="#ff7f0e", lw=1.6)
    ax[2].set(title="(c) Banks live on UPI", ylabel="number of banks")
    for a in ax:
        a.xaxis.set_major_locator(mdates.YearLocator(2))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        a.axvline(pd.Timestamp(START_DATE), color="grey", ls=":", lw=1)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_hist(df, path):
    d = df[df["date"] >= START_DATE].reset_index(drop=True)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
    bins = np.arange(-30, 41, 3)
    for a, t, lab in zip(ax, TARGETS, "ab"):
        g = d[t].pct_change() * 100
        early, late = g[(d["date"] < "2022-01-01")].dropna(), g[(d["date"] >= "2022-01-01")].dropna()
        a.hist(early, bins=bins, color="#9ecae1", edgecolor="white", label=f"Feb 2018 - Dec 2021 (n={len(early)})")
        a.hist(late, bins=bins, color="#d95f02", edgecolor="white", alpha=0.85, label=f"Jan 2022 - Oct 2026 (n={len(late)})")
        a.axvline(0, color="k", lw=0.8)
        a.set(title=f"({lab}) {TARGETS[t]['name']}: month-on-month growth", xlabel="growth (%)", ylabel="months")
        a.set_ylim(0, a.get_ylim()[1] * 1.4)
        a.legend(loc="upper right", fontsize=6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_overfit(res, curves, train, test, target, path):
    cfg = TARGETS[target]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    degs = list(range(1, MAX_TREND_DEGREE + 1))
    for space in SPACES:
        ax[0].plot(degs, [res[space][k]["train_MAPE"] for k in degs], ls="--", marker="o", ms=3,
                   color=COLORS[space], label=f"{space} target: train")
        ax[0].plot(degs, [res[space][k]["test_MAPE"] for k in degs], ls="-", marker="s", ms=3,
                   color=COLORS[space], label=f"{space} target: test")
    ax[0].set_yscale("log")
    ax[0].set(xlabel="polynomial degree of the time index", ylabel="MAPE (%)",
              title="(a) Trend-only polynomial: error vs degree")
    ax[0].legend(ncol=1)
    hist = train.tail(24)
    ax[1].plot(hist["date"], hist[target] / cfg["plot_div"], "k-", lw=1.4, label="actual (train)")
    ax[1].plot(test["date"], test[target] / cfg["plot_div"], "k-o", ms=2.5, lw=1.4, label="actual (test)")
    for (space, deg), c, ls in [(("raw", 1), COLORS["raw"], "-"), (("raw", 6), COLORS["raw"], ":"),
                                (("log", 1), COLORS["log"], "-"), (("log", 6), COLORS["log"], ":")]:
        ax[1].plot(test["date"], curves[(space, deg)] / cfg["plot_div"], color=c, ls=ls, lw=1.4,
                   label=f"{space}, degree {deg}")
    ax[1].set(title="(b) Extrapolation over the 12 test months", ylabel=f"{cfg['name']} ({cfg['plot_unit']})")
    ax[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax[1].tick_params(axis="x", rotation=30)
    ax[1].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_test(preds_main, df, path):
    """Main window: 12-month recursive forecast with 90% bootstrap band. Rows volume/value, columns models."""
    fig, ax = plt.subplots(2, 4, figsize=(7.4, 3.9), sharex=True)
    for i, t in enumerate(TARGETS):
        cfg, p = TARGETS[t], preds_main[t]
        for j, name in enumerate(MODEL_NAMES):
            a = ax[i, j]
            act = p[(p["model"] == "Drift")]
            dates = pd.to_datetime(act["date"])
            a.plot(dates, act["actual"] / cfg["plot_div"], "k-o", ms=2, lw=1.3, label="actual")
            for space in SPACES:
                q = p[(p["model"] == name) & (p["space"] == space)]
                a.plot(dates, q["recursive"] / cfg["plot_div"], color=COLORS[space], lw=1.3, label=f"{space} target")
                a.fill_between(dates, q["pi_lo"] / cfg["plot_div"], q["pi_hi"] / cfg["plot_div"], color=COLORS[space],
                               alpha=0.15, lw=0)
            a.plot(dates, act["recursive"] / cfg["plot_div"], color="#7570b3", ls="--", lw=1, label="drift")
            ymin = min(act["actual"].min(), act["recursive"].min()) / cfg["plot_div"]
            ymax = act["actual"].max() / cfg["plot_div"]
            a.set_ylim(ymin * 0.85, ymax * 1.25)
            a.set_title(f"{'abcdefgh'[i * 4 + j]}) {cfg['name']}: {name}", fontsize=7.5)
            a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
            a.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
            a.tick_params(axis="x", rotation=40)
            if j == 0:
                a.set_ylabel(f"{cfg['plot_unit']}")
    ax[0, 0].legend(fontsize=5.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_rolling(rec_tables, path):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for a, t, lab in zip(ax, TARGETS, "ab"):
        rec = rec_tables[t]
        x = pd.to_datetime([c + "-01" for c in rec.columns]) + pd.offsets.MonthBegin(12)     # window end month
        for name in MODEL_NAMES:
            a.plot(x, rec.loc[f"{name}|raw"], color=MODEL_COLORS[name], marker="o", ms=3, lw=1.2, label=f"{name} raw")
            a.plot(x, rec.loc[f"{name}|log"], color=MODEL_COLORS[name], marker="s", ms=3, lw=1.0, ls=":",
                   label=f"{name} log")
        a.plot(x, rec.loc["Drift"], "k--", lw=1.6, label="drift")
        a.plot(x, rec.loc["Persistence"], color="grey", ls="-.", lw=1.4, label="persistence")
        a.set_yscale("log")
        a.set(title=f"({lab}) {TARGETS[t]['name']}: 12-month recursive MAPE", xlabel="last month of test window",
              ylabel="MAPE (%)")
        a.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
        a.tick_params(axis="x", rotation=30)
    ax[1].legend(fontsize=5.5, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_month(month_res, path):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), sharex=True)
    for a, t, lab in zip(ax, TARGETS, "ab"):
        m = month_res[t]
        x = np.arange(1, 13)
        for name in MODEL_NAMES:
            a.plot(x, [m["ape"][name][k] for k in x], color=MODEL_COLORS[name], marker="o", ms=3, lw=1.2, label=name)
        a.plot(x, [m["ape"]["Persistence"][k] for k in x], color="grey", ls="--", lw=1.3, label="persistence")
        for k in (10, 11):
            a.axvspan(k - 0.5, k + 0.5, color="#fdd49e", alpha=0.35, lw=0)
        a.set_xticks(x)
        a.set_xticklabels(MONTH_ABBR, rotation=40)
        a.set(title=f"({lab}) {TARGETS[t]['name']}: one-step error by month", ylabel="mean absolute % error")
    ax[0].legend(fontsize=6, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_forecast(fc_all, df, path):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for a, t, lab in zip(ax, TARGETS, "ab"):
        cfg, f = TARGETS[t], fc_all[t]
        h = df[df["date"] >= "2023-01-01"]
        a.plot(h["date"], h[t] / cfg["plot_div"], "k-", lw=1.6, label="actual")
        dates = pd.to_datetime([d + "-01" for d in f["_dates"]])
        for name in MODEL_NAMES:
            sp = f["_space_by_cv"][name]
            e = f[f"{name}|{sp}"]
            a.plot(dates, np.array(e["point"]) / cfg["plot_div"], color=MODEL_COLORS[name], lw=1.4,
                   label=f"{name} ({sp})")
            a.fill_between(dates, np.array(e["lo"]) / cfg["plot_div"], np.array(e["hi"]) / cfg["plot_div"],
                           color=MODEL_COLORS[name], alpha=0.10, lw=0)
        a.axvline(df["date"].max(), color="grey", ls=":", lw=1)
        a.set(title=f"({lab}) {cfg['name']} scenarios, Nov 2026 - Oct 2027", ylabel=f"{cfg['name']} ({cfg['plot_unit']})")
        a.xaxis.set_major_locator(mdates.YearLocator())
        a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax[0].legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------ data summary
def eda_summary(df):
    d = df[df["date"] >= START_DATE].reset_index(drop=True)
    s = {}
    for t in TARGETS:
        v = d[t]
        mom = v.pct_change() * 100
        s[t] = {"first": float(v.iloc[0]), "last": float(v.iloc[-1]), "min": float(v.min()),
                "max": float(v.max()), "mean": float(v.mean()), "std": float(v.std()),
                "growth_factor": float(v.iloc[-1] / v.iloc[0]),
                "yoy_last_pct": float((v.iloc[-1] / v.iloc[-13] - 1) * 100),
                "yoy_first_pct": float((v.iloc[12] / v.iloc[0] - 1) * 100),
                "mean_mom_last12_pct": float(mom.tail(12).mean()),
                "median_mom_pct": float(mom.median()),
                "median_mom_early_pct": float(mom[d["date"] < "2022-01-01"].median()),
                "median_mom_late_pct": float(mom[d["date"] >= "2022-01-01"].median()),
                "sd_mom_early_pct": float(mom[d["date"] < "2022-01-01"].std()),
                "sd_mom_late_pct": float(mom[d["date"] >= "2022-01-01"].std()),
                "months_with_decline": int((mom < 0).sum()),
                "months_total": int(len(mom) - 1),
                "largest_mom_drop_pct": float(mom.min())}
    s["banks"] = {"first": int(d["banks"].iloc[0]), "last": int(d["banks"].iloc[-1]),
                  "added_last12": int(d["banks"].iloc[-1] - d["banks"].iloc[-13])}
    s["bank_slope_per_month"] = float(LinearRegression().fit(
        np.arange(BANK_TREND_WINDOW).reshape(-1, 1), df.tail(BANK_TREND_WINDOW)["banks"].values).coef_[0])
    v = d.set_index("date")["volume_mn"]
    ratio = (v / v.rolling(12, center=True).mean()).dropna()
    s["seasonal_ratio_volume"] = {int(m): float(x) for m, x in ratio.groupby(ratio.index.month).mean().items()}
    s["corr_logvol_logbanks"] = float(np.corrcoef(np.log(d["volume_mn"]), np.log(d["banks"]))[0, 1])
    s["avg_ticket_first"] = float(d["value_cr"].iloc[0] * 10 / d["volume_mn"].iloc[0])      # Rs per txn
    s["avg_ticket_last"] = float(d["value_cr"].iloc[-1] * 10 / d["volume_mn"].iloc[-1])
    return s


def self_check(df):
    """The fast vectorised recursion must equal the slow pandas reference."""
    for space in SPACES:
        data = usable(make_features(df, "volume_mn", space))
        train = data[data["date"] <= pd.Timestamp(MAIN_ORIGIN)]
        spec = model_specs()["Ridge"]
        m = clone(spec["est"]).set_params(regressor__model__alpha=5.0).fit(train[ALL_FEATURES].to_numpy(), train["y_s"].to_numpy())
        hist = df[df["date"] <= pd.Timestamp(MAIN_ORIGIN)]
        dates = pd.date_range(hist["date"].max() + pd.offsets.MonthBegin(1), periods=12, freq="MS")
        fb = forecast_banks(hist, 12)
        a = simulate_paths(m, hist, "volume_mn", space, dates, fb)[0]
        b = recursive_forecast_reference(m, hist, "volume_mn", space, dates, fb)
        assert np.allclose(a, b, rtol=1e-9), f"fast and reference recursion differ ({space})"
    print("self-check passed: vectorised recursion == pandas reference")


TAB_DIR = Path(".")


def main():
    global TAB_DIR, ORIGINS, BOOT_B
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(here / "data" / "upi_monthly_cleaned.csv"))
    ap.add_argument("--out", default=str(here / "results"))
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 origins, 100 bootstrap paths")
    a = ap.parse_args()
    out_dir = Path(a.out)
    fig_dir, TAB_DIR = out_dir / "figures", out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    if a.quick:
        ORIGINS, BOOT_B = [ORIGINS[-2], ORIGINS[-1]], 100
    np.random.seed(SEED)
    set_style()

    df, checks = load_data(a.data)
    print("data checks:", checks)
    self_check(df)
    results = {"config": {"seed": SEED, "start_date": START_DATE, "test_months": TEST_MONTHS,
                          "forecast_months": FORECAST_MONTHS, "max_cv_splits": MAX_CV_SPLITS,
                          "bootstrap_paths": BOOT_B, "pi_level": PI_LEVEL, "origins": [o[:7] for o in ORIGINS],
                          "main_origin": MAIN_ORIGIN[:7], "n_features": len(ALL_FEATURES),
                          "poly_candidate_sets": {k: list(v) for k, v in POLY_SETS.items()},
                          "python": platform.python_version(), "sklearn": sklearn.__version__,
                          "pandas": pd.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__},
               "data_checks": checks, "eda": eda_summary(df)}

    fig_eda(df, fig_dir / "fig1_eda.png")
    fig_hist(df, fig_dir / "fig2_growth_hist.png")

    over, curves, tr, te = trend_overfit_experiment(df, "volume_mn")
    results["overfit_volume"] = {s: {str(k): v for k, v in d.items()} for s, d in over.items()}
    over_v, _, _, _ = trend_overfit_experiment(df, "value_cr")
    results["overfit_value"] = {s: {str(k): v for k, v in d.items()} for s, d in over_v.items()}
    fig_overfit(over, curves, tr, te, "volume_mn", fig_dir / "fig3_overfit.png")

    # ---- all windows x both targets, in parallel
    jobs = [(t, o, ti, oi) for ti, t in enumerate(TARGETS) for oi, o in enumerate(ORIGINS)]
    outs = Parallel(n_jobs=a.jobs, verbose=5)(
        delayed(run_window)(df, t, o, BOOT_B, ti, oi, detail=(o == MAIN_ORIGIN)) for t, o, ti, oi in jobs)
    win = {t: {} for t in TARGETS}
    preds_all = {t: [] for t in TARGETS}
    for t, o, res, pr in outs:
        win[t][o] = res
        preds_all[t].append(pr)
    preds_all = {t: pd.concat(v, ignore_index=True) for t, v in preds_all.items()}

    main_key = MAIN_ORIGIN[:7]
    preds_main = {}
    rec_tables = {}
    results["rolling"] = {}
    for t in TARGETS:
        cfg = TARGETS[t]
        results[t] = win[t][main_key]
        summ, rec = rolling_summary(win, t)
        rec_tables[t] = rec
        results["rolling"][t] = {"windows": {o: {k: win[t][o][k] for k in ("n_train", "cv_splits", "train_range",
                                                                        "test_range", "selected_by_cv", "best_per_space")}
                                             for o in win[t]},
                                 **summ}
        preds_all[t].to_csv(TAB_DIR / f"rolling_predictions_{cfg['short']}.csv", index=False)
        preds_main[t] = preds_all[t][preds_all[t]["origin"] == main_key]
        rows = []
        for o in win[t]:
            for k, v in win[t][o]["models"].items():
                m, s = k.split("|")
                rows.append({"origin": o, "model": m, "target_space": s, "cv_MAPE": v["cv_MAPE"],
                             "cv_MAPE_sd": v["cv_MAPE_sd"], "onestep_MAPE": v["onestep"]["MAPE"],
                             "recursive_MAPE": v["recursive"]["MAPE"], "recursive_RMSE": v["recursive"]["RMSE"],
                             "recursive_R2": v["recursive"]["R2"], "pi_coverage": v["pi_coverage"],
                             "pi_width_pct": v["pi_width_pct"], "params": json.dumps(v["params"])})
            for k, v in win[t][o]["baselines"].items():
                rows.append({"origin": o, "model": k, "target_space": "-", "onestep_MAPE": v["onestep"]["MAPE"],
                             "recursive_MAPE": v["recursive"]["MAPE"], "recursive_RMSE": v["recursive"]["RMSE"],
                             "recursive_R2": v["recursive"]["R2"]})
        pd.DataFrame(rows).to_csv(TAB_DIR / f"metrics_all_windows_{cfg['short']}.csv", index=False)
        main_rows = [r for r in rows if r["origin"] == main_key]
        pd.DataFrame(main_rows).to_csv(TAB_DIR / f"metrics_{cfg['short']}.csv", index=False)
        print(f"\n=== {cfg['name']} (final window) ===")
        for k, v in win[t][main_key]["models"].items():
            print(f"{k:<16} cv={v['cv_MAPE']:.2f}+-{v['cv_MAPE_sd']:.2f} one={v['onestep']['MAPE']:.2f} "
                  f"rec={v['recursive']['MAPE']:.2f} cover={v['pi_coverage']:.2f} {v['params']}")
        for k, v in win[t][main_key]["baselines"].items():
            print(f"{k:<16} one={v['onestep']['MAPE']:.2f} rec={v['recursive']['MAPE']:.2f}")
        print("selected by CV:", win[t][main_key]["selected_by_cv"])

    month_res, groups = month_analysis(preds_all)
    results["by_month"], results["error_groups"] = month_res, groups

    # ---- final forecast beyond the data
    fouts = Parallel(n_jobs=a.jobs)(delayed(run_forecast)(df, t, BOOT_B, ti) for ti, t in enumerate(TARGETS))
    fc_all = {}
    for t, f, fc in fouts:
        fc_all[t] = f
        fc.to_csv(TAB_DIR / f"forecast_{TARGETS[t]['short']}.csv", index=False)
    results["forecast"] = fc_all
    results["last_observed"] = {t: float(df[t].iloc[-1]) for t in TARGETS}

    fig_test(preds_main, df, fig_dir / "fig4_final_window.png")
    fig_rolling(rec_tables, fig_dir / "fig5_rolling.png")
    fig_month(month_res, fig_dir / "fig6_error_by_month.png")
    fig_forecast(fc_all, df, fig_dir / "fig7_forecast.png")

    (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print(f"\nDone. Results in {out_dir}")


if __name__ == "__main__":
    main()
