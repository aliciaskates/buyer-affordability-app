"""Build county-year affordability table: Zillow home value vs Census (SAIPE) median income + Freddie Mac rate."""
import sys, pandas as pd, numpy as np
raw, out = sys.argv[1], sys.argv[2]

# Income (SAIPE), 2015-2024
frames = []
for y in range(2015, 2025):
    s = pd.read_excel(f"{raw}/saipe_{y}.xls", header=3, dtype={"State FIPS Code": str, "County FIPS Code": str})
    s = s[s["County FIPS Code"].astype(int) != 0]
    s = pd.DataFrame({"fips": s["State FIPS Code"].astype(int).astype(str).str.zfill(2) + s["County FIPS Code"].astype(int).astype(str).str.zfill(3),
                      "year": y, "income": pd.to_numeric(s["Median Household Income"], errors="coerce")})
    frames.append(s)
inc = pd.concat(frames)
print("income rows", len(inc), "missing", inc.income.isna().sum())

# Home values: annual average of monthly ZHVI
z = pd.read_csv(f"{raw}/zhvi_county.csv")
z["fips"] = z.StateCodeFIPS.astype(str).str.zfill(2) + z.MunicipalCodeFIPS.astype(str).str.zfill(3)
dates = [c for c in z.columns if c[:2] == "20"]
zl = z.melt(id_vars=["fips", "RegionName", "State", "Metro"], value_vars=dates, var_name="date", value_name="home_value")
zl["year"] = zl.date.str[:4].astype(int)
zy = zl.groupby(["fips", "RegionName", "State", "Metro", "year"], dropna=False).home_value.mean().reset_index()

# Mortgage rate: annual average
r = pd.read_csv(f"{raw}/mortgage30.csv", parse_dates=["observation_date"])
ry = r.groupby(r.observation_date.dt.year).MORTGAGE30US.mean().rename("rate").reset_index().rename(columns={"observation_date": "year"})
print(ry[ry.year >= 2015].round(2).to_string(index=False))

df = zy.merge(inc, on=["fips", "year"], how="inner").merge(ry, on="year")
down = 0.20; n = 360
i = df.rate / 100 / 12
df["monthly_pi"] = df.home_value * (1 - down) * i / (1 - (1 + i) ** -n)
df["pay_share"] = df.monthly_pi * 12 / df.income      # principal+interest as share of income
df["price_to_income"] = df.home_value / df.income
df = df.dropna(subset=["home_value", "income"])
df.to_csv(f"{out}/county_affordability.csv", index=False)
print("joined rows", len(df), "counties per year:"); print(df.groupby("year").fips.nunique().to_string())
