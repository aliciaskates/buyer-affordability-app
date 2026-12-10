"""Build the inputs for the app's forecast tab.

Run:  python scripts/build_forecast.py data_raw data
Needs: statsmodels (pip install statsmodels). The app itself does not need statsmodels; it reads the CSVs made here.

What it does
1. 2025-2026 "nowcast": real Zillow county prices and real Freddie Mac rates. Census income stops at 2024,
   so county income is projected forward with the national income trend.
2. 2027 forecast: an ARIMA model on the national monthly Zillow index predicts how much prices change.
   2,000 simulated price paths give the likely range (10th to 90th percentile).
3. Backtest: fit the same model on data through 2022, predict 2023-2024, and compare with what happened.
   Two simple baselines are scored the same way: "prices stay flat" and "prices keep their long-run trend".
Rates are NOT forecast. The app shows rate scenarios instead.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")  # statsmodels prints convergence notes for some grid orders
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
rng_seed = 7510
N_SIMS = 2000
TERM = 360
DOWN = 0.20


def payment_share(value, income, rate):
    i = rate / 100 / 12
    return value * (1 - DOWN) * i / (1 - (1 + i) ** -TERM) * 12 / income


def wmedian(v, w):
    m = v.notna() & w.notna()
    v, w = v[m].to_numpy(), w[m].to_numpy()
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return v[o][np.searchsorted(cw, cw[-1] / 2)]


# ---------------------------------------------------------------- inputs
aff = pd.read_csv(out / "county_affordability.csv", dtype={"fips": str})
pop = pd.read_csv(out / "county_acs_2024.csv", dtype={"fips": str})[["fips", "population"]]
aff = aff.merge(pop, on="fips", how="left")

us = pd.read_csv(raw / "zhvi_metro.csv")
us = us[us.RegionType == "country"].iloc[0]
dates = [c for c in us.index if c[:2] in ("19", "20")]
price = pd.Series(us[dates].astype(float).values, index=pd.to_datetime(dates)).dropna()
price.index = price.index.to_period("M")
print(f"US home value index: {price.index[0]} to {price.index[-1]}, {len(price)} months")

r = pd.read_csv(raw / "mortgage30.csv", parse_dates=["observation_date"])
rate_year = r.groupby(r.observation_date.dt.year).MORTGAGE30US.mean()
latest_rate = float(r.MORTGAGE30US.iloc[-1])
latest_rate_date = r.observation_date.iloc[-1].date()

z = pd.read_csv(raw / "zhvi_county.csv")
z["fips"] = z.StateCodeFIPS.astype(str).str.zfill(2) + z.MunicipalCodeFIPS.astype(str).str.zfill(3)
zc = [c for c in z.columns if c[:4] in ("2025", "2026")]
zl = z.melt(id_vars="fips", value_vars=zc, var_name="date", value_name="home_value")
zl["year"] = zl.date.str[:4].astype(int)
county_new = zl.groupby(["fips", "year"]).home_value.mean().reset_index()
months_2026 = sorted(c for c in zc if c.startswith("2026"))
print(f"County prices 2026: {months_2026[0]} to {months_2026[-1]} ({len(months_2026)} months)")


# ---------------------------------------------------------------- income trend
def income_growth(last_year):
    """Yearly growth of the typical (population-weighted median) county income, from a log-linear trend."""
    t = aff[aff.year <= last_year].groupby("year").apply(lambda g: wmedian(g.income, g.population))
    slope = np.polyfit(t.index, np.log(t.values), 1)[0]
    return float(np.exp(slope) - 1)


g_full = income_growth(2024)
print(f"Income trend 2015-2024: {g_full:.2%} per year")


# ---------------------------------------------------------------- ARIMA on log prices
def fit_best(series):
    """Pick the ARIMA(p,1,q) order with the lowest AIC on log prices (with drift)."""
    y = np.log(series)
    best = None
    for p in range(1, 5):
        for q in range(0, 3):
            try:
                res = ARIMA(y, order=(p, 1, q), trend="t").fit()
            except Exception:
                continue
            if best is None or res.aic < best[0]:
                best = (res.aic, (p, 1, q), res)
    return best[1], best[2]


def simulate(res, steps):
    """N_SIMS simulated future paths of the price index (rows = months, columns = paths)."""
    sims = res.simulate(nsimulations=steps, repetitions=N_SIMS, anchor="end",
                        rng=np.random.default_rng(rng_seed))
    return np.exp(np.asarray(sims).reshape(steps, N_SIMS))


# ---------------------------------------------------------------- backtest: train through 2022, test 2023-2024
train = price[price.index <= pd.Period("2022-12", "M")]
order_bt, res_bt = fit_best(train)
steps = 24
fc = np.exp(res_bt.get_forecast(steps).predicted_mean.to_numpy())
fc_idx = pd.period_range("2023-01", periods=steps, freq="M")
fc = pd.Series(fc, index=fc_idx)
base22 = price[price.index.year == 2022].mean()
# Second baseline: keep growing at the average monthly rate of the training years (long-run trend).
drift = np.log(train).diff().mean()
trend_fc = pd.Series(train.iloc[-1] * np.exp(drift * np.arange(1, steps + 1)), index=fc_idx)
g_bt = income_growth(2022)

c22 = aff[aff.year == 2022].set_index("fips")
bt_rows = []
for y in (2023, 2024):
    actual_idx = price[price.index.year == y].mean()
    model_idx = fc[fc.index.year == y].mean()
    trend_idx = trend_fc[trend_fc.index.year == y].mean()
    act = aff[aff.year == y].set_index("fips")
    k = c22.index.intersection(act.index)
    w = act.loc[k, "population"]
    inc = c22.loc[k, "income"] * (1 + g_bt) ** (y - 2022)
    rt = rate_year[y]  # actual rate: the backtest scores the price and income parts, not rates
    bt_rows.append({
        "year": y,
        "actual_share": wmedian(act.loc[k, "pay_share"], w),
        "model_share": wmedian(payment_share(c22.loc[k, "home_value"] * model_idx / base22, inc, rt), w),
        "flat_share": wmedian(payment_share(c22.loc[k, "home_value"], inc, rt), w),
        "trend_share": wmedian(payment_share(c22.loc[k, "home_value"] * trend_idx / base22, inc, rt), w),
        "actual_price_change": actual_idx / base22 - 1,
        "model_price_change": model_idx / base22 - 1,
        "flat_price_change": 0.0,
        "trend_price_change": trend_idx / base22 - 1,
    })
bt = pd.DataFrame(bt_rows)
bt["model_error_pts"] = (bt.model_share - bt.actual_share) * 100
bt["flat_error_pts"] = (bt.flat_share - bt.actual_share) * 100
bt["trend_error_pts"] = (bt.trend_share - bt.actual_share) * 100
bt.to_csv(out / "forecast_backtest.csv", index=False)
print(f"\nBacktest model ARIMA{order_bt}, income trend {g_bt:.2%}/yr")
print(bt.round(4).to_string(index=False))

# ---------------------------------------------------------------- full model: forecast to Dec 2027
order, res = fit_best(price)
last = price.index[-1]
steps = (pd.Period("2027-12", "M") - last).n
paths = simulate(res, steps)
fidx = pd.period_range(last + 1, periods=steps, freq="M")
print(f"\nFull model ARIMA{order}, forecasting {fidx[0]} to {fidx[-1]}")

# Price change from the 2026 county average we use (the months Zillow has published so far) to the 2027 average.
base26 = price[[p for p in price.index if p.year == 2026 and str(p) <= months_2026[-1][:7]]].mean()
in27 = np.array([p.year == 2027 for p in fidx])
f27 = paths[in27].mean(axis=0) / base26
q = np.percentile(f27, [10, 50, 90])
print(f"2027 vs 2026 price change: 10th {q[0] - 1:+.1%}, median {q[1] - 1:+.1%}, 90th {q[2] - 1:+.1%}")

monthly = pd.DataFrame({"month": price.index.astype(str), "value": price.values, "kind": "actual"})
monthly = monthly[monthly.month >= "2015-01"]
fm = pd.DataFrame({"month": fidx.astype(str), "value": np.median(paths, axis=1),
                   "lo": np.percentile(paths, 10, axis=1), "hi": np.percentile(paths, 90, axis=1),
                   "kind": "forecast"})
pd.concat([monthly, fm]).to_csv(out / "forecast_prices_monthly.csv", index=False)

# ---------------------------------------------------------------- county rows for 2025-2026
c24 = aff[aff.year == 2024][["fips", "income"]]
rows = county_new.merge(c24, on="fips", how="inner").dropna(subset=["home_value", "income"])
rows["income"] = rows.income * (1 + g_full) ** (rows.year - 2024)
rows["rate"] = rows.year.map(rate_year)
rows.to_csv(out / "forecast_county.csv", index=False)
print(f"County nowcast rows: {len(rows)} ({rows.groupby('year').fips.nunique().to_dict()})")

pd.DataFrame([{
    "income_growth": g_full, "n_months": len(price), "price_f10": q[0], "price_f50": q[1], "price_f90": q[2],
    "latest_rate": latest_rate, "latest_rate_date": latest_rate_date, "zillow_last_month": months_2026[-1][:7],
    "arima_order": str(order), "backtest_order": str(order_bt), "backtest_income_growth": g_bt,
    "rate_2025": rate_year[2025], "rate_2026": rate_year[2026],
}]).to_csv(out / "forecast_meta.csv", index=False)
print("Saved forecast_backtest.csv, forecast_prices_monthly.csv, forecast_county.csv, forecast_meta.csv")
