"""Where Can a Typical Family Still Afford a Home?  CS7510 final project Streamlit app.

Run:  streamlit run app.py
Data files are built by scripts/build_affordability.py, scripts/build_extras.py and
scripts/build_forecast.py (see README).

Layout follows the "martini glass" structure from class: story tabs first (author-driven,
one headline + chart + interpretation per question), then an "Explore it yourself" tab (reader-driven).

Headlines and the numbers in the interpretations are f-strings, so they update when the reader
moves a slider or changes the sidebar settings.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
THRESHOLD = 0.30          # common rule of thumb: housing costs above 30% of income are unaffordable
TERM_MONTHS = 360         # 30-year fixed mortgage

# Colors: blue = more affordable, red = less affordable, gray midpoint at 30%
BLUE, BLUE_LIGHT, GRAY_MID, RED_LIGHT, RED = "#1c5cab", "#86b6ef", "#f0efec", "#f2a3a2", "#c23a3a"
SERIES_1, SERIES_2, SERIES_3 = "#2a78d6", "#eb6834", "#1baf7a"
GRAY_LINE = "#8a8984"
SEQUENTIAL = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
DIVERGING = [[0.0, BLUE], [0.3, BLUE_LIGHT], [0.5, GRAY_MID], [0.7, RED_LIGHT], [1.0, RED]]
SOURCE = ("Sources: Zillow Home Value and Rent Indexes; U.S. Census Bureau SAIPE and ACS 2020-2024; "
          "Freddie Mac 30-year rate via FRED.")

st.set_page_config(page_title="Can a Typical Family Afford a Home?", layout="wide")


# ---------------------------------------------------------------- data and helpers
@st.cache_data
def load():
    """Load the prepared CSVs once; Streamlit reuses the result on every rerun."""
    aff = pd.read_csv(DATA / "county_affordability.csv", dtype={"fips": str})
    acs = pd.read_csv(DATA / "county_acs_2024.csv", dtype={"fips": str})
    rent = pd.read_csv(DATA / "county_rent.csv", dtype={"fips": str})
    with open(DATA / "counties.geojson") as f:
        geo = json.load(f)
    aff = aff.merge(acs[["fips", "population"]], on="fips", how="left")
    aff["county"] = aff.RegionName + ", " + aff.State
    return aff, acs, rent, geo


@st.cache_data
def load_forecast():
    """Forecast inputs made by scripts/build_forecast.py (ARIMA price forecast, backtest, 2025-26 county rows)."""
    county = pd.read_csv(DATA / "forecast_county.csv", dtype={"fips": str})
    monthly = pd.read_csv(DATA / "forecast_prices_monthly.csv")
    backtest = pd.read_csv(DATA / "forecast_backtest.csv")
    meta = pd.read_csv(DATA / "forecast_meta.csv").iloc[0]
    return county, monthly, backtest, meta


def monthly_payment(value, down, rate_pct):
    """Principal + interest on a 30-year fixed loan (standard amortization formula)."""
    i = np.asarray(rate_pct) / 100 / 12
    return value * (1 - down) * i / (1 - (1 + i) ** -TERM_MONTHS)


def add_costs(df, down, tax_ins, rate_override=None):
    """Add monthly payment and payment-as-share-of-income columns for the chosen buyer assumptions."""
    df = df.copy()
    rate = df.rate if rate_override is None else rate_override
    df["payment"] = monthly_payment(df.home_value, down, rate) + df.home_value * tax_ins / 12
    df["pay_share"] = df.payment * 12 / df.income
    return df


def wmedian(values, weights):
    """Population-weighted median: the share faced by the typical American, not the typical county."""
    m = values.notna() & weights.notna()
    v, w = values[m].to_numpy(), weights[m].to_numpy()
    if len(v) == 0:
        return np.nan
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return v[o][np.searchsorted(cw, cw[-1] / 2)]


def pct(x, d=0):
    return f"{x * 100:.{d}f}%"


def interpretation(text):
    st.markdown(f"**Interpretation:** {text}")


def threshold_line(fig, axis="y"):
    """Dashed 30% reference line, used on every payment-share chart."""
    if axis == "y":
        fig.add_hline(y=THRESHOLD, line_dash="dash", line_color=GRAY_LINE,
                      annotation_text="30% affordability line", annotation_position="top left")
    else:
        fig.add_vline(x=THRESHOLD, line_dash="dash", line_color=GRAY_LINE)
    return fig


aff, acs, rent, geo = load()
YEARS = sorted(aff.year.unique())
STATES = sorted(aff.State.dropna().unique())

# ---------------------------------------------------------------- sidebar: buyer assumptions (apply to all tabs)
st.sidebar.title("Buyer assumptions")
down = st.sidebar.slider("Down payment", 0, 30, 20, step=5, format="%d%%") / 100
include_ti = st.sidebar.checkbox("Include property tax and insurance (about 1.5% of home value per year)")
tax_ins = 0.015 if include_ti else 0.0
st.sidebar.caption("These settings change every tab. The payment is a 30-year fixed mortgage at that year's "
                   "average Freddie Mac rate. Income data ends in 2024.")

data = add_costs(aff, down, tax_ins)


@st.cache_data
def national_trend(df):
    rows = []
    for y, g in df.groupby("year"):
        rows.append({"year": y,
                     "Typical American (population-weighted)": wmedian(g.pay_share, g.population),
                     "Typical county (unweighted)": g.pay_share.median(),
                     "share_people_over": g.loc[g.pay_share > THRESHOLD, "population"].sum() / g.population.sum(),
                     "rate": g.rate.iloc[0]})
    return pd.DataFrame(rows)


trend = national_trend(data)
KEY = "Typical American (population-weighted)"
t15, t24 = trend.iloc[0], trend.iloc[-1]

# ---------------------------------------------------------------- headline + tabs
st.title(f"In 2024, the mortgage on a typical home took {pct(t24[KEY])} of a typical income, "
         f"up from {pct(t15[KEY])} in 2015")
st.caption("For first-time buyers: how much of a paycheck does buying a home take, where, and why did it change?")

tab_intro, tab_where, tab_why, tab_rent, tab_renters, tab_next, tab_explore, tab_end = st.tabs(
    ["The big picture", "Where is it worst?", "Prices or rates?", "Rent or buy?", "Renters stretched",
     "Will waiting help?", "Explore it yourself", "Takeaways and limits"])

# ---- Tab 1: the big picture (central question)
with tab_intro:
    st.markdown(
        "This app compares the **monthly mortgage payment on a typical home** with the **typical household "
        "income** in about 3,000 U.S. counties from 2015 to 2024. A common rule of thumb says housing is "
        "unaffordable when it takes more than **30% of income**.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Payment share of income, 2024", pct(t24[KEY], 1),
              f"{(t24[KEY] - t15[KEY]) * 100:+.1f} pts since 2015", delta_color="inverse")
    c2.metric("People living in counties over 30%, 2024", pct(t24.share_people_over),
              f"{(t24.share_people_over - t15.share_people_over) * 100:+.0f} pts since 2015", delta_color="inverse")
    c3.metric("Average 30-year mortgage rate, 2024", f"{t24.rate:.2f}%", f"{t24.rate - t15.rate:+.2f} pts since 2015",
              delta_color="inverse")

    long = trend.melt(id_vars="year", value_vars=[KEY, "Typical county (unweighted)"], var_name="Measure",
                      value_name="share")
    fig = px.line(long, x="year", y="share", color="Measure", markers=True,
                  color_discrete_sequence=[SERIES_1, SERIES_2],
                  labels={"share": "Mortgage payment as % of income", "year": "Year"})
    threshold_line(fig)
    fig.add_vrect(x0=2021.5, x1=2023.5, fillcolor="#eeeeea", opacity=0.6, line_width=0, layer="below",
                  annotation_text="Rates jump", annotation_position="top")
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    fig.update_traces(line_width=2, marker_size=8, hovertemplate="%{x}: %{y:.1%}<extra>%{fullData.name}</extra>")
    fig.update_layout(title="The typical mortgage payment took a much bigger bite of income after 2021",
                      legend=dict(orientation="h", y=-0.2), hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    interpretation(
        "Between 2015 and 2021, the payment-to-income metric remained relatively steady for both the typical "
        "individual and across U.S. counties. After 2021, however, home buyers experienced a sharp rise in "
        "the share of earnings required for a monthly mortgage. County-level trends displayed a parallel upward "
        "trajectory during this period. While financial strain eased slightly from 2023 to 2024, overall "
        "affordability levels remained markedly worse than pre-2021 baselines.")
    st.caption(SOURCE)

# ---- Tab 2: where is it worst?
with tab_where:
    c1, c2 = st.columns([2, 1])
    year = c1.select_slider("Year", options=YEARS, value=YEARS[-1], key="map_year")
    metric = c2.radio("Color counties by", ["Payment as % of income", "Home price-to-income ratio"])
    d = data[data.year == year]
    over = d.pay_share > THRESHOLD
    st.subheader(f"In {year}, {pct(d.loc[over, 'population'].sum() / d.population.sum())} of people lived in a county "
                 f"where the typical home payment was over 30% of income")
    if metric.startswith("Payment"):
        col, rng, fmt, label, scale = "pay_share", (0, 0.6), ".0%", "Payment / income", DIVERGING
        title = f"{label} by county, {year} (gray = 30% line; red = less affordable)"
    else:
        col, rng, fmt, label, scale = "price_to_income", (1, 9), ".1f", "Price / income", SEQUENTIAL
        title = f"{label} by county, {year} (darker = a home costs more years of income)"
    fig = px.choropleth(d, geojson=geo, locations="fips", color=col, scope="usa",
                        color_continuous_scale=scale, range_color=rng, hover_name="county",
                        hover_data={"fips": False, col: f":{fmt}", "home_value": ":$,.0f", "income": ":$,.0f"},
                        labels={col: label, "home_value": "Typical home value", "income": "Median income"})
    fig.update_traces(marker_line_width=0.1, marker_line_color="white")
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=0), height=560, title=title,
                      coloraxis_colorbar=dict(tickformat=fmt, title=label))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("White counties have no Zillow data.")
    interpretation(
        "The West Coast, South Florida, and the Eastern seaboard exhibit significantly lower affordability, "
        "evidenced by substantially elevated payment-to-income percentages across counties in 2024, compared to "
        "the interior United States. Specific urban centers such as Austin and Nashville, along with targeted "
        "areas throughout North Carolina, similarly show heightened financial strain for buyers.")

    sy = d.groupby("State").apply(lambda g: wmedian(g.pay_share, g.population), include_groups=False)
    sy = sy.sort_values().rename("share").reset_index()
    sy["side"] = np.where(sy.share > THRESHOLD, "Above 30%", "At or below 30%")
    fig2 = px.bar(sy, x="share", y="State", orientation="h", color="side",
                  color_discrete_map={"Above 30%": RED, "At or below 30%": BLUE},
                  labels={"share": "Population-weighted median payment / income", "State": ""})
    threshold_line(fig2, axis="x")
    fig2.update_xaxes(tickformat=".0%")
    fig2.update_traces(hovertemplate="%{y}: %{x:.1%}<extra></extra>")
    fig2.update_layout(height=900, title=f"Typical payment share by state, {year}", legend_title_text="", bargap=0.25)
    st.plotly_chart(fig2, use_container_width=True)
    st.caption(SOURCE)

# ---- Tab 3: prices or rates?
with tab_why:
    base = data[data.year == 2019].set_index("fips")
    now = data[data.year == 2024].set_index("fips")
    k = base.index.intersection(now.index)
    b, n = base.loc[k], now.loc[k]
    r19, r24 = b.rate.iloc[0], n.rate.iloc[0]

    def share(v, inc, r):
        return (monthly_payment(v, down, r) + v * tax_ins / 12) * 12 / inc

    w = n.population
    s19 = wmedian(share(b.home_value, b.income, r19), w)
    s24 = wmedian(share(n.home_value, n.income, r24), w)
    # Change one factor at a time from 2019 and hold the other two at their 2019 levels.
    d_price = wmedian(share(n.home_value, b.income, r19), w) - s19
    d_income = wmedian(share(b.home_value, n.income, r19), w) - s19
    d_rate = wmedian(share(b.home_value, b.income, r24), w) - s19
    overlap = (s24 - s19) - (d_price + d_income + d_rate)
    price_growth = wmedian(n.home_value / b.home_value - 1, w)
    income_growth = wmedian(n.income / b.income - 1, w)

    st.subheader(f"From 2019 to 2024, higher home prices added {d_price * 100:.0f} points to the typical payment "
                 f"share and higher rates added {d_rate * 100:.0f}, while rising incomes took back only "
                 f"{-d_income * 100:.0f}")
    st.markdown("Each bar changes **one thing at a time** from 2019 to 2024 and holds the other two at "
                "their 2019 levels.")
    m1, m2, m3 = st.columns(3)
    m1.metric("Home value, 2019-24", f"+{price_growth * 100:.0f}%")
    m2.metric("Income, 2019-24", f"+{income_growth * 100:.0f}%")
    m3.metric("30-year rate, 2024", f"{r24:.2f}%", f"{r24 - r19:+.2f} pts since 2019",
              delta_color="inverse")

    steps = ["2019 actual", "Higher<br>home prices", "Higher<br>incomes", "Higher<br>rates",
             "Overlap<br>(not additive)", "2024 actual"]
    vals = [s19, d_price, d_income, d_rate, overlap, s24]
    fig = go.Figure(go.Waterfall(
        x=steps, y=vals, measure=["absolute", "relative", "relative", "relative", "relative", "total"],
        text=[pct(s19, 1)] + [f"{v * 100:+.1f} pts" for v in vals[1:5]] + [pct(s24, 1)],
        textposition="outside", connector={"line": {"color": GRAY_LINE, "width": 1}},
        increasing={"marker": {"color": RED}}, decreasing={"marker": {"color": BLUE}},
        totals={"marker": {"color": "#52514e"}}, hoverinfo="skip"))
    top = max(s19 + d_price, s19 + d_price + d_income + d_rate, s24)
    fig.update_yaxes(tickformat=".0%", range=[0, top * 1.15], title="Payment as % of income (typical American)")
    fig.update_xaxes(tickangle=0)
    fig.update_layout(showlegend=False, height=500, xaxis_title="",
                      title="How the payment share went from 2019 to 2024: red raised it, blue lowered it")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(SOURCE)
    interpretation(
        "Comparing 2019 to 2024, the payment-to-income metric for a typical American shows a clear upward shift in "
        "costs over time. Breaking down this overall change shows how much came from higher home prices, higher "
        f"incomes, and higher interest rates. Higher home prices alone would have added {d_price * 100:.1f} "
        f"percentage points to the payment share, but rising incomes offset {-d_income * 100:.1f} points of that, "
        f"because incomes grew about half as fast as prices ({pct(income_growth)} vs. {pct(price_growth)}). Applying "
        f"2024 interest rates to 2019 home prices and incomes led to a {d_rate * 100:.1f} percentage point jump, "
        f"with nothing to offset it. Adding these individual shifts to the 2019 level of {pct(s19, 1)} gives "
        f"{pct(s19 + d_price + d_income + d_rate, 1)}, slightly {'above' if overlap < 0 else 'below'} the actual "
        f"2024 figure of {pct(s24, 1)}. This gap shows that the three changes overlap rather than simply adding up.")

    with st.expander("Assumptions and limitations of this breakdown"):
        st.markdown(
            "- **One change at a time.** Each bar starts from 2019 and changes one factor to its 2024 level. The "
            "other two stay at 2019 levels.\n"
            "- **The pieces do not add up exactly.** The payment share is a ratio (payment divided by income) and the "
            "payment formula is not a straight line in the rate. So the changes overlap, and the leftover is shown "
            "as its own bar.\n"
            "- **The starting year matters.** Starting from 2024 and undoing one change at a time gives different "
            "sizes: prices +8.1, rates +6.9 and incomes -6.8 points (default settings). Prices stay the largest "
            "single change and rates the second, but the income offset is much bigger in that version.\n"
            "- **Income is for all households, not buyers.** The Census median includes owners who bought long "
            "ago. First-time buyers often earn less, so their real share is likely higher.\n"
            "- **Typical home, not starter home.** Zillow's index tracks mid-priced homes.\n"
            "- **One national rate.** Each year uses the average Freddie Mac rate. Real buyers pay more or less "
            "based on credit, points and loan type.\n"
            "- **Not proof of cause.** Prices, incomes and rates affect each other. For example, higher rates can "
            "slow price growth. The breakdown shows size, not cause.\n"
            "- **Numbers in the interpretation** use the default settings (20% down, no tax or insurance). The "
            "chart updates with the sidebar.")

    st.markdown("#### What if rates came down?")
    test_rate = st.slider("Try a mortgage rate", 2.0, 9.0, float(round(r24 * 4) / 4), 0.25, format="%.2f%%")
    d24 = aff[aff.year == 2024]
    whatif = add_costs(d24, down, tax_ins, rate_override=test_rate)
    s = wmedian(whatif.pay_share, whatif.population)
    people_over = whatif.loc[whatif.pay_share > THRESHOLD, "population"].sum() / whatif.population.sum()
    c1, c2 = st.columns(2)
    c1.metric("Typical payment share at this rate (2024 prices)", pct(s, 1))
    c2.metric("People in counties over 30%", pct(people_over))
    st.markdown(f"At **{test_rate:.2f}%**, the typical buyer would spend **{pct(s, 1)}** of income on the mortgage, "
                f"and **{pct(people_over)}** of Americans would live in a county above the 30% line.")
    curve = pd.DataFrame({"rate": np.arange(2, 9.01, 0.25)})
    curve["share"] = [wmedian(add_costs(d24, down, tax_ins, rate_override=r).pay_share, d24.population)
                      for r in curve.rate]
    fig3 = px.line(curve, x="rate", y="share", labels={"rate": "Mortgage rate (%)", "share": "Payment / income"})
    fig3.add_vline(x=test_rate, line_color=SERIES_2)
    threshold_line(fig3)
    fig3.update_traces(line_color=SERIES_1, line_width=2, hovertemplate="%{x:.2f}%: %{y:.1%}<extra></extra>")
    fig3.update_yaxes(tickformat=".0%", rangemode="tozero")
    fig3.update_layout(title="Typical payment share at 2024 prices, by mortgage rate")
    st.plotly_chart(fig3, use_container_width=True)
    st.caption(SOURCE)

# ---- Tab 4: rent or buy?
with tab_rent:
    c1, c2 = st.columns([1, 2])
    ryear = c1.select_slider("Year", options=YEARS, value=YEARS[-1], key="rent_year")
    states = c2.multiselect("Filter states (empty = all)", STATES, key="rent_states")
    d = add_costs(aff[aff.year == ryear], down, 0.015).merge(rent[rent.year == ryear], on=["fips", "year"])
    d = d.dropna(subset=["rent", "population"])  # dots are sized by population; CT has none before 2022
    if states:
        d = d[d.State.isin(states)]
    if d.empty:
        st.warning("No counties with Zillow rent data match this selection. Try another year or state.")
    else:
        own_more = (d.payment > d.rent).mean()
        gap = (d.payment - d.rent).median()
        st.subheader(f"In {ryear}, owning the typical home cost more each month than renting in {pct(own_more)} "
                     f"of the {len(d):,} counties with rent data")
        st.markdown(f"In the typical county, owning cost **\\${abs(gap):,.0f} a month "
                    f"{'more' if gap > 0 else 'less'}** than renting. Owning cost includes about 1.5% a year for "
                    "property tax and insurance.")
        d["Cheaper option"] = np.where(d.payment > d.rent, "Renting cheaper", "Owning cheaper")
        lim = max(d.rent.max(), d.payment.max()) * 1.05
        fig = px.scatter(d, x="rent", y="payment", color="Cheaper option", size="population", size_max=30,
                         hover_name="county", color_discrete_map={"Renting cheaper": RED, "Owning cheaper": BLUE},
                         labels={"rent": "Typical monthly rent ($)", "payment": "Monthly cost to own ($)"})
        fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", line=dict(dash="dash", color=GRAY_LINE),
                                 name="Own = rent", hoverinfo="skip"))
        fig.update_traces(marker=dict(line=dict(width=1, color="white"), opacity=0.8),
                          hovertemplate="<b>%{hovertext}</b><br>Rent $%{x:,.0f}<br>Own $%{y:,.0f}<extra></extra>",
                          selector=dict(mode="markers"))
        fig.update_xaxes(tickprefix="$", tickformat=",", range=[0, d.rent.max() * 1.1])
        fig.update_yaxes(tickprefix="$", tickformat=",", range=[0, lim])
        fig.update_layout(title=f"Monthly cost to own vs. rent, {ryear} (above the line = renting is cheaper)",
                          height=560)
        st.plotly_chart(fig, use_container_width=True)
        interpretation(
            f"Owning cost more than renting in {pct(own_more)} of the {len(d):,} counties with Zillow rent data. "
            "However, Zillow's rent "
            "data covers mostly larger counties, so this may not hold in rural areas. The chart also ignores the "
            "equity an owner builds, so it does not mean renting is always the better choice.")
    st.caption("Zillow rent data covers fewer, mostly larger counties, especially before 2022. " + SOURCE)

# ---- Tab 5: renters stretched
with tab_renters:
    a = acs[acs.renters >= 1000].merge(aff[["fips", "county", "State"]].drop_duplicates(), on="fips", how="left")
    pick = st.selectbox("State", ["All states"] + STATES, key="renter_state")
    sel = a if pick == "All states" else a[a.State == pick]
    if sel.empty:
        st.warning("No counties with at least 1,000 renter households in this state.")
    else:
        burden, severe = sel.renter_burden_share.median(), sel.renter_severe_share.median()
        where = "the typical U.S. county" if pick == "All states" else f"the typical county in {pick}"
        st.subheader(f"In {where}, {pct(burden)} of renters already spend 30% or more of their income on rent, "
                     f"and {pct(severe)} spend more than half")
        c1, c2 = st.columns(2)
        c1.metric("Median share of renters paying 30%+", pct(burden))
        c2.metric("Median share paying 50%+ (severe)", pct(severe))
        fig = px.histogram(sel, x="renter_burden_share", nbins=40, color_discrete_sequence=[SERIES_1],
                           labels={"renter_burden_share": "Share of renters paying 30%+ of income on rent"})
        fig.update_traces(marker_line_color="white", marker_line_width=1,
                          hovertemplate="%{x:.0%}: %{y} counties<extra></extra>")
        fig.update_xaxes(tickformat=".0%")
        fig.update_layout(yaxis_title="Number of counties", bargap=0.05,
                          title="How many counties have each level of renter burden (ACS 2020-2024)")
        st.plotly_chart(fig, use_container_width=True)
        interpretation(
            f"Census data shows that in {where}, {pct(burden)} of renters already spend 30% or more of income on "
            "rent, which leaves little to save for a down payment.")
    st.caption("Counties with at least 1,000 renter households. Source: U.S. Census Bureau, ACS 2020-2024 5-year "
               "estimates, table B25070.")

# ---- Tab 6: will waiting help? (time series forecast)
with tab_next:
    fc_county, fc_monthly, fc_bt, meta = load_forecast()
    fc = add_costs(fc_county.merge(acs[["fips", "population"]], on="fips", how="left"), down, tax_ins)
    g = meta.income_growth
    today = float(meta.latest_rate)
    scenarios = {"Rates fall to 6%": 6.0, f"Rates stay at today's {today:.2f}%": today, "Rates rise to 8%": 8.0}

    headline = st.empty()  # filled in below, once the 2027 numbers are calculated
    st.markdown(
        "A **forecast** uses past patterns to estimate future years. It is a best guess with a range, not a promise. "
        "Here, 2025 and 2026 use real Zillow prices and real mortgage rates. Census income is only published "
        "through 2024, so income for those years is estimated. 2027 is a forecast.")
    pick = st.radio("Mortgage rate in 2027", list(scenarios), index=1, horizontal=True)

    # 2015-2026: typical American's payment share each year
    hist = trend[["year", KEY]].rename(columns={KEY: "share"})
    now = pd.DataFrame([{"year": y, "share": wmedian(gq.pay_share, gq.population)} for y, gq in fc.groupby("year")])
    s26 = now.share.iloc[-1]

    # 2027: 2026 county prices grow by the ARIMA price change; income grows by its trend; rate from the scenario
    c26 = fc[fc.year == 2026]
    def share_2027(price_factor, rate):
        v = c26.home_value * price_factor
        pay = monthly_payment(v, down, rate) + v * tax_ins / 12
        return wmedian(pay * 12 / (c26.income * (1 + g)), c26.population)
    proj = {name: [share_2027(meta[f"price_f{q}"], r) for q in (10, 50, 90)] for name, r in scenarios.items()}
    lo, mid, hi = proj[pick]
    s19_nat = trend.loc[trend.year == 2019, KEY].iloc[0]
    move = "down from" if mid < s26 - 0.005 else "up from" if mid > s26 + 0.005 else "about the same as"
    headline.subheader(
        f"At a {scenarios[pick]:g}% rate, the typical mortgage in 2027 would take about {pct(mid, 1)} of income, "
        f"{move} {pct(s26, 1)} in 2026 and {'still above' if mid > s19_nat else 'below'} {pct(s19_nat, 1)} in 2019")

    m1, m2, m3 = st.columns(3)
    m1.metric("Payment share, 2024 (real)", pct(t24[KEY], 1))
    m2.metric(f"2026 so far (rate {meta.rate_2026:.2f}%)", pct(s26, 1), f"{(s26 - t24[KEY]) * 100:+.1f} pts vs. 2024",
              delta_color="inverse")
    m3.metric("2027 forecast", pct(mid, 1))
    m3.caption(f"Likely range {pct(lo, 1)} to {pct(hi, 1)}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.year, y=hist.share, mode="lines+markers", name="Real data",
                             line=dict(color=BLUE, width=3), hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
    bridge = pd.concat([hist.tail(1), now])
    fig.add_trace(go.Scatter(x=bridge.year, y=bridge.share, mode="lines+markers", name="Real prices and rates, estimated income",
                             line=dict(color=BLUE, width=3, dash="dot"), hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
    for name, (l, m_, h) in proj.items():
        chosen = name == pick
        if chosen:
            fig.add_trace(go.Scatter(x=[2026, 2027, 2027, 2026], y=[s26, h, l, s26], fill="toself",
                                     fillcolor="rgba(235,104,52,0.18)", line=dict(width=0), hoverinfo="skip",
                                     name="Likely range (10th-90th percentile)"))
        fig.add_trace(go.Scatter(x=[2026, 2027], y=[s26, m_], mode="lines+markers+text",
                                 text=["", f"{m_ * 100:.1f}% at {scenarios[name]:g}%"],
                                 textposition="middle right", showlegend=False,
                                 line=dict(color=SERIES_2 if chosen else GRAY_LINE, width=3 if chosen else 1.5,
                                           dash="dash"),
                                 hovertemplate=f"{name}<br>2027: %{{y:.1%}}<extra></extra>"))
    threshold_line(fig)
    fig.update_yaxes(tickformat=".0%", rangemode="tozero", title="Payment as % of income (typical American)")
    fig.update_xaxes(range=[2014.5, 2029.2], tickvals=list(range(2015, 2028)))
    fig.update_layout(height=480, legend=dict(orientation="h", y=-0.15),
                      title="The typical payment share: real data, 2025-26 so far, and a 2027 forecast")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Zillow prices through {meta.zillow_last_month}; Freddie Mac rates through {meta.latest_rate_date}. "
               f"Income after 2024 grows {g * 100:.1f}% a year, the 2015-2024 trend. {SOURCE}")
    low_r, high_r = min(scenarios.values()), max(scenarios.values())
    p_low, p_high = proj[[k for k, v in scenarios.items() if v == low_r][0]][1], \
        proj[[k for k, v in scenarios.items() if v == high_r][0]][1]
    interpretation(
        f"In 2025 and 2026, the payment share {'eased' if s26 < t24[KEY] else 'rose'} to {pct(s26, 1)} "
        f"(from {pct(t24[KEY], 1)} in 2024). Rates were slightly lower ({meta.rate_2026:.2f}% in 2026), home "
        f"prices were nearly flat, and incomes are estimated to keep growing. For 2027, the model expects home "
        f"prices to change only {meta.price_f50 - 1:+.1%} (likely range {meta.price_f10 - 1:+.1%} to "
        f"{meta.price_f90 - 1:+.1%}), so prices alone are unlikely to bring much relief. The rate matters far more: "
        f"at {low_r:g}% the share would be about {pct(p_low, 1)}, and at {high_r:g}% about {pct(p_high, 1)}. That "
        f"is a {(p_high - p_low) * 100:.1f}-point gap, compared with about {(hi - lo) * 100:.1f} from the "
        f"price range. For a first-time buyer, waiting helps mainly if rates fall, and even then payments stay "
        f"above the {pct(s19_nat, 1)} of 2019.")

    with st.expander("How the forecast works"):
        st.markdown(
            f"1. **Home prices: an ARIMA model.** ARIMA is a standard time series model. It learns the trend and "
            f"momentum in a series from its own past. It was fit to {meta.n_months} "
            f"months of the national Zillow index (March 2000 to {meta.zillow_last_month}), using ARIMA{meta.arima_order} on log prices. The "
            f"order was picked by AIC, a score that rewards fit and penalizes extra terms. 2,000 simulated paths "
            f"give the likely range.\n"
            f"2. **Income: the 2015-2024 trend** of the typical county income, about {g * 100:.1f}% a year.\n"
            "3. **Rates: scenarios, not a forecast.** Rates depend on Federal Reserve decisions and the economy, "
            "which no simple model predicts well. The radio buttons above show three possible paths.\n"
            "4. **Counties:** each county's 2026 price grows by the national forecast, and its income by the "
            "national trend. The chart shows the population-weighted median, as on the other tabs.")
        mp = fc_monthly.copy()
        fig_m = go.Figure()
        f_ = mp[mp.kind == "forecast"]
        fig_m.add_trace(go.Scatter(x=list(f_.month) + list(f_.month[::-1]), y=list(f_.hi) + list(f_.lo[::-1]),
                                   fill="toself", fillcolor="rgba(235,104,52,0.18)", line=dict(width=0),
                                   hoverinfo="skip", name="Likely range"))
        a_ = mp[mp.kind == "actual"]
        fig_m.add_trace(go.Scatter(x=a_.month, y=a_.value, name="Real", line=dict(color=BLUE, width=2),
                                   hovertemplate="%{x}: $%{y:,.0f}<extra></extra>"))
        fig_m.add_trace(go.Scatter(x=f_.month, y=f_.value, name="Forecast (median)",
                                   line=dict(color=SERIES_2, width=2, dash="dash"),
                                   hovertemplate="%{x}: $%{y:,.0f}<extra></extra>"))
        fig_m.update_yaxes(tickprefix="$", tickformat=",.0f", title="Typical U.S. home value")
        fig_m.update_layout(height=360, title="National home value: real (monthly) and ARIMA forecast",
                            legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig_m, use_container_width=True)

    with st.expander("How well did the model do on past years? (backtest)"):
        st.markdown(
            "To test the method, the same steps were run using only data through 2022. Then the predictions for "
            "2023 and 2024 were compared with what really happened. Two simple guesses were scored the same way: "
            "**prices stay flat**, and **prices keep their long-run trend**. Real rates were used, so this tests "
            "the price and income parts. Numbers use the default settings (20% down, no tax or insurance).")
        bt = fc_bt.rename(columns={"actual_share": "Real", "model_share": "ARIMA model",
                                   "flat_share": "Prices stay flat", "trend_share": "Long-run trend"})
        long = bt.melt(id_vars="year", value_vars=["Real", "ARIMA model", "Prices stay flat", "Long-run trend"],
                       var_name="Method", value_name="share")
        fig_b = px.bar(long, x="year", y="share", color="Method", barmode="group",
                       text=long.share.map(lambda x: pct(x, 1)),
                       color_discrete_sequence=["#52514e", SERIES_2, GRAY_LINE, SERIES_3])
        fig_b.update_traces(textposition="outside", hovertemplate="%{y:.1%}<extra></extra>")
        fig_b.update_yaxes(tickformat=".0%", range=[0, long.share.max() * 1.15],
                           title="Payment share (typical American)")
        fig_b.update_xaxes(dtick=1, title="")
        fig_b.update_layout(height=380, title="Predicted vs. real payment share, model trained through 2022",
                            legend_title_text="")
        st.plotly_chart(fig_b, use_container_width=True)
        err = pd.DataFrame({
            "Method": ["ARIMA model", "Prices stay flat", "Long-run trend"],
            "Average miss (percentage points)": [fc_bt.model_error_pts.abs().mean(), fc_bt.flat_error_pts.abs().mean(),
                                                 fc_bt.trend_error_pts.abs().mean()]}).round(2)
        st.dataframe(err, hide_index=True)
        st.markdown(
            "All three methods came within about 1 percentage point. The ARIMA model predicted almost no price "
            "change after prices dipped in late 2022, so it did about as well as assuming flat prices. Prices then "
            "rose 2.4% (2023) and 5.8% (2024). With only two test years, no method clearly wins.")

    with st.expander("Limitations of the forecast"):
        st.markdown(
            "- **Rates drive the answer, and rates are not forecast.** The scenario you pick moves 2027 more than "
            "the price forecast does.\n"
            "- **Income after 2024 is estimated**, so 2025 and 2026 are not fully real. If incomes grow slower "
            "than the trend, the real share is higher.\n"
            "- **One national price forecast** is applied to every county. Local markets can move very differently.\n"
            "- **The range only covers price uncertainty.** It does not include income or rate uncertainty, so "
            "the true range is wider.\n"
            "- **2026 uses January to October prices** and rates through late November.\n"
            "- **The backtest has only two years**, so it cannot prove the model is accurate.")

# ---- Tab 7: explore it yourself (reader-driven)
with tab_explore:
    left, right = st.columns([1, 3])
    state = left.selectbox("State", STATES, index=STATES.index("TX"), key="explore_state")
    options = sorted(data.loc[data.State == state, "county"].unique())
    default = [o for o in options if o.startswith("Travis")][:1] or options[:1]
    picks = left.multiselect("Counties (up to 3)", options, default=default, max_selections=3)
    d = data[data.county.isin(picks)]
    if d.empty:
        right.warning("Pick at least one county to see its trend.")
    else:
        last = d[d.year == d.year.max()].sort_values("pay_share", ascending=False)
        top = last.iloc[0]
        left.metric(f"Share of income on the mortgage: {top.county}, {int(top.year)}", pct(top.pay_share, 1))
        verdict = "above" if top.pay_share > THRESHOLD else "at or below"
        # "\$" stops Streamlit from reading two dollar signs as a math formula
        right.markdown(f"In **{int(top.year)}**, a typical home in **{top.county}** was worth "
                       f"**\\${top.home_value:,.0f}**. With {pct(down)} down, the monthly payment was "
                       f"**\\${top.payment:,.0f}**, or **{pct(top.pay_share, 1)}** of the median income "
                       f"(\\${top.income:,.0f}), which is **{verdict}** the 30% line.")
        fig = px.line(d, x="year", y="pay_share", color="county", markers=True,
                      color_discrete_sequence=[SERIES_1, SERIES_2, SERIES_3],
                      labels={"pay_share": "Payment as % of income", "year": "Year", "county": "County"})
        threshold_line(fig)
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
        fig.update_traces(line_width=2, marker_size=8, hovertemplate="%{x}: %{y:.1%}<extra>%{fullData.name}</extra>")
        fig.update_layout(title="Mortgage payment as share of median income", hovermode="x unified")
        right.plotly_chart(fig, use_container_width=True)

        with st.expander("See the data behind this chart"):
            table = d[["year", "county", "home_value", "income", "rate", "payment", "pay_share"]].round(
                {"home_value": 0, "income": 0, "rate": 2, "payment": 0, "pay_share": 3})
            st.dataframe(table, hide_index=True, use_container_width=True)
            st.download_button("Download as CSV", data=table.to_csv(index=False),
                               file_name=f"affordability_{state}.csv", mime="text/csv")
    st.caption(SOURCE)

# ---- Tab 8: takeaways and limits
with tab_end:
    t21 = trend.loc[trend.year == 2021].iloc[0]
    st.subheader("Main takeaway for first-time buyers")
    st.markdown(
        f"From 2021 to 2024, the mortgage on a typical home went from **{pct(t21[KEY])} to {pct(t24[KEY])}** of a "
        f"typical income. From 2019 to 2024, home prices grew {pct(price_growth)} while incomes grew only "
        f"{pct(income_growth)}, and higher rates added a cost that income growth did not cover. Where you buy "
        f"matters as much as when: {pct(t24.share_people_over)} of Americans live in counties above the 30% line, "
        "and waiting helps mainly if rates fall. Before you buy, use the **Explore it yourself** tab with your own "
        "down payment, turn on taxes and insurance, and see how a 1-point rate change moves your payment.")
    st.markdown("""
**Limitations**
- Zillow values and Census income are model-based estimates.
- The rate is a national average, so real buyers' rates differ.
- Property tax and insurance vary a lot by place.
- Zillow rent data covers mostly larger counties.
- Connecticut cannot be matched after 2021 because of a county code change.

**Data sources**
- Zillow Home Value Index (ZHVI) and Observed Rent Index (ZORI): zillow.com/research/data
- U.S. Census Bureau, Small Area Income and Poverty Estimates (SAIPE), 2015-2024
- U.S. Census Bureau, American Community Survey 5-year estimates, 2020-2024 (tables B01003, B25003, B25070)
- Freddie Mac 30-year fixed mortgage rate, via FRED (series MORTGAGE30US)

**AI use and disclosure**

I used Claude (Anthropic), model Claude Opus 5.5, through Claude Code to assist with writing the data download
and join scripts, making the charts, and helping with the prototype Streamlit app. Also used Gemini to help with
grammar and rephrasing on the report.
""")
