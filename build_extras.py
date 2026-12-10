"""County extras: ACS 2020-2024 (population, tenure, rent burden) and Zillow annual rent."""
import sys, pandas as pd
raw, out = sys.argv[1], sys.argv[2]

def acs(t):
    df = pd.read_csv(f"{raw}/acs5_2024_{t}.dat", sep="|", dtype=str)
    df = df[df.GEO_ID.str.startswith("0500000US")].copy()
    df["fips"] = df.GEO_ID.str[-5:]
    return df.set_index("fips")

pop = acs("b01003"); ten = acs("b25003"); rb = acs("b25070")
n = lambda s: pd.to_numeric(s, errors="coerce")
x = pd.DataFrame(index=pop.index)
x["population"] = n(pop.B01003_E001)
x["owner_share"] = n(ten.B25003_E002) / n(ten.B25003_E001)
denom = n(rb.B25070_E001) - n(rb.B25070_E011)
x["renters"] = n(rb.B25070_E001)
x["renter_burden_share"] = sum(n(rb[f"B25070_E0{i:02d}"]) for i in (7, 8, 9, 10)) / denom
x["renter_severe_share"] = n(rb.B25070_E010) / denom
x.reset_index().to_csv(f"{out}/county_acs_2024.csv", index=False)
print("acs counties", len(x)); print(x.describe().round(3).to_string())

z = pd.read_csv(f"{raw}/zori_county.csv")
z["fips"] = z.StateCodeFIPS.astype(str).str.zfill(2) + z.MunicipalCodeFIPS.astype(str).str.zfill(3)
dates = [c for c in z.columns if c[:2] == "20"]
zl = z.melt(id_vars="fips", value_vars=dates, var_name="date", value_name="rent")
zl["year"] = zl.date.str[:4].astype(int)
zy = zl.groupby(["fips", "year"]).rent.mean().dropna().round(0).reset_index()
zy.to_csv(f"{out}/county_rent.csv", index=False)
print("rent rows", len(zy), zy.groupby("year").fips.nunique().to_dict())
