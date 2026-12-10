# Where Can a Typical Family Still Afford a Home?

CS7510 Communication and Presentation, Fall 2026, final project. Alicia Ruggiero.

A Streamlit app for first-time home buyers. It compares the monthly mortgage payment on a typical home with typical household income in about 3,000 U.S. counties, 2015-2024. It adds 2025-2026 estimates and a 2027 forecast.

**Live app:** (https://housing-affordability-calc.streamlit.app/)

## What is in this folder

| Path | What it is |
|---|---|
| `app.py` | The Streamlit app |
| `requirements.txt` | Libraries the app needs (Streamlit Community Cloud installs these) |
| `data/` | Processed data files the app reads (8 MB) |
| `scripts/` | Scripts that build `data/` from the raw downloads |
| `scripts/requirements-rebuild.txt` | Extra libraries needed only to rebuild the data |
| `.gitignore` | Tells git which files not to upload (hidden on a Mac; that is normal) |

## App tabs

1. **The big picture:** national payment share, 2015-2024.
2. **Where is it worst?:** county map and states above or below 30%.
3. **Prices or rates?:** how much of the change came from prices, incomes and rates.
4. **Rent or buy?:** monthly cost of owning vs. renting by county.
5. **Renters stretched:** share of renters paying 30% or more of income on rent.
6. **Will waiting help?:** 2025-2026 estimates and a 2027 forecast with rate scenarios.
7. **Explore it yourself:** pick a state and county.
8. **Takeaways and limits.**

The sidebar settings (down payment, tax and insurance) change every tab.

## Run the app on your computer

1. Install Python 3.11 or later.
2. Open a terminal in this folder and install the libraries:

   ```bash
   pip install -r requirements.txt
   ```

3. Start the app:

   ```bash
   streamlit run app.py
   ```

4. The app opens at http://localhost:8501. To stop it, press Control+C in the terminal.

## Deploy the app online (Streamlit Community Cloud, free)

You need a free GitHub account. You do not need to use git commands.

**Step 1. Put the folder on GitHub**

1. Sign in at https://github.com.
2. Click **+** (top right), then **New repository**.
3. Name it `housing-affordability-app`. Choose **Public**. Leave the other options alone. Click **Create repository**.
4. On the next page, click **uploading an existing file**.
5. Open this folder in Finder. Select everything inside it (`app.py`, `requirements.txt`, `README.md`, `charts_notebook.ipynb`, and the `data` and `scripts` folders). Drag them onto the GitHub page.
6. Wait for every file to finish uploading. Then click **Commit changes**.
7. Check that the repository shows `app.py` and `requirements.txt` at the top level, not inside another folder.

**Step 2. Deploy on Streamlit**

1. Go to https://share.streamlit.io and sign in with GitHub. Allow access when it asks.
2. Click **Create app**, then choose to deploy from GitHub.
3. Fill in:
   - Repository: `your-username/housing-affordability-app`
   - Branch: `main`
   - Main file path: `app.py`
   - App URL: pick a short name, for example `housing-affordability`
4. Click **Deploy**. The first start takes a few minutes while it installs the libraries.
5. Copy the app link and paste it at the top of this README and in your report.

**If something goes wrong**

- **"ModuleNotFoundError":** `requirements.txt` is missing or not at the top level of the repository.
- **"FileNotFoundError: data/...":** the `data` folder did not upload, or it is inside another folder.
- **To update the app:** upload the changed file to GitHub again (**Add file**, then **Upload files**). The app picks up the change within a minute.
- **The app shows old numbers after you upload new data files:** the app keeps data in memory. In your Streamlit dashboard (https://share.streamlit.io), open the app's menu and click **Reboot app**.

## Rebuild the data (optional)

The raw downloads are not included because of their size (272 MB). To rebuild `data/`, download these files into a folder named `data_raw/` next to `app.py`:

| File | Source |
|---|---|
| `zhvi_county.csv` | Zillow Home Value Index, county, all homes, smoothed, seasonally adjusted: https://www.zillow.com/research/data/ |
| `zhvi_metro.csv` | Zillow Home Value Index, metro and U.S. (the "United States" row is used for the forecast): https://www.zillow.com/research/data/ |
| `zori_county.csv` | Zillow Observed Rent Index, county: https://www.zillow.com/research/data/ |
| `mortgage30.csv` | Freddie Mac 30-year fixed rate via FRED: https://fred.stlouisfed.org/series/MORTGAGE30US |
| `saipe_2015.xls` ... `saipe_2024.xls` | Census SAIPE state and county estimates: https://www.census.gov/programs-surveys/saipe/data/datasets.html |
| `acs5_2024_b01003.dat`, `acs5_2024_b25003.dat`, `acs5_2024_b25070.dat` | Census ACS 2020-2024 5-year table-based summary files: https://www2.census.gov/programs-surveys/acs/summary_file/2024/table-based-SF/ |
| `counties.geojson` | https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json |

Then run, in this order:

```bash
pip install -r scripts/requirements-rebuild.txt
```

```bash
python scripts/build_affordability.py data_raw data
```

```bash
python scripts/build_extras.py data_raw data
```

```bash
python scripts/build_forecast.py data_raw data
```

```bash
cp data_raw/counties.geojson data/
```

## Method in brief

- **Home value:** yearly average of Zillow's monthly home value index (typical, middle-third home).
- **Income:** Census SAIPE median household income for each county and year.
- **Payment:** 30-year fixed mortgage at that year's average Freddie Mac rate. Default 20% down. The reader can change the down payment and add about 1.5% of home value per year for property tax and insurance.
- **Affordability measure:** yearly payment divided by median income. Above 30% counts as unaffordable.
- **National figures** are population-weighted medians (ACS 2020-2024 population), so they describe the typical American, not the typical county.
- **Prices, incomes or rates:** start from 2019 and change one factor at a time to its 2024 level, holding the other two at 2019. The leftover is shown as an overlap bar, because the pieces do not add up exactly.
- **Forecast:** 2025-2026 use real Zillow county prices and real rates, with income projected by the 2015-2024 income trend. 2027 prices come from an ARIMA model on the national monthly Zillow index (order picked by AIC; 2,000 simulated paths give the 10th-90th percentile range). Rates are shown as scenarios (6%, today's rate, 8%), not forecast. A backtest trained through 2022 compares the model with "prices stay flat" and "long-run trend" baselines on 2023-2024.

## Limitations

- Income is the median for all households, not only buyers. First-time buyers often earn less.
- Zillow's index tracks a typical home, not a starter home.
- One national rate per year; real buyers pay more or less based on credit and loan type.
- The payment leaves out PMI, HOA fees and maintenance unless the tax and insurance option is on, and that option uses one flat rate for every county.
- Connecticut is missing for 2022-2024 because the Census switched to planning regions that do not match Zillow's counties.
- Population weights come from `county_acs_2024.csv`, but they are merged into every historical year from 2015 through 2024, meaning the 2015, 2016, and subsequent historical calculations use the same 2024 county population weights rather than each year's population. Done to hold the population distribution constant so that changes in the national affordability measure are less influenced by population migration.
- The breakdowns show size, not cause.
- The forecast range covers price uncertainty only; income and rate uncertainty make the true range wider.

## AI use and disclosure

- **Tool:** Claude (Anthropic), model Claude Opus 5.5, used through Claude Code.
- **Purpose and scope:** finding and downloading data sources; data-cleaning, join and forecast scripts (`scripts/`); the Streamlit app layout and Plotly charts (`app.py`); this README.
- **My contribution and verification:** These were all my ideas and direction. First I came up with the topic and some potential data sources I was familar with, and had Claude clean, and merge together. I checked the code and the data outputs before using these. Then I made a rough POC plots and data exploration, after I was happy with the direction and had a vision for how I wanted to make this website I had Claude generate code to make the visuals more striking. Then I made a ROUGH POC streamline web app. This is complicated with all of the (f"fill in the {blanks}"), so I automated that step. I wrote all the interpretations. Claude wrote the code for the ARIMA model, as I have never made that before... but I ran it throughouly, checked the output, and researched the model. There were no significant results found, and frankly I didn't expect there to be. 
