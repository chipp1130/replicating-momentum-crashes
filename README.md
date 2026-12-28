# Replicating Momentum Crashes

Code for "Replicating Momentum Crashes" (Connor Hipp, 2026), which rebuilds Daniel and Moskowitz (2016, *Journal of Financial Economics*) from raw CRSP data and tests their dynamic momentum strategy out of sample through December 2025.

The replication covers their original sample, 1927:01 to 2013:03. The extension runs from 2013:04 to 2025:12 and is split at publication (2016:09).

![Static vs dynamic momentum](output/figures/figure2_static_vs_dynamic.png)

## Main results

| | DM16 | This replication | After publication (2016:09 to 2025:12) |
|---|---|---|---|
| WML mean return, % per year (1927:01 to 2013:03) | 17.9 | 18.6 | |
| WML Sharpe ratio (1934:01 to 2013:03) | 0.68 | 0.70 | 0.66 |
| Dynamic strategy Sharpe ratio | 1.19 | 1.23 | 0.90 |
| Bear-market beta of WML, β<sub>B</sub> | -1.131 | -1.128 | |
| Alpha of the dynamic strategy on Mkt and WML, % per year | | 14.26 (t = 6.3) | 3.63 (t = 2.0) |

The replication matches DM16 closely, and the dynamic strategy still has the highest Sharpe ratio after publication. Its alpha falls by about 75%, though, and without April 2020 and January 2023 the post-publication alpha drops to 0.64% (t = 0.4).

## Repository layout

```
pull_crsp.py        downloads the raw CRSP files from WRDS into raw/
build_momentum.py   builds the momentum decile portfolios -> output/momentum_monthly.csv
analysis.py         regressions, dynamic strategy, figures and tables -> output/
output/
  momentum_monthly.csv   monthly decile 1-10 returns, WML, WML_nyse, Mkt-RF and RF, 1927:01-2025:12
  figures/               Figures 1 and 2 of the paper
  tables/                Tables 1-4 as CSV and as LaTeX tabulars (\input into the paper)
```

## Data

The raw data is not included. CRSP is licensed through WRDS and cannot be redistributed, so `raw/` is listed in `.gitignore`.

**CRSP (WRDS account required).** Running `pull_crsp.py` writes four files to `raw/`:

- `msf.csv.gz`: the legacy monthly stock file (`crsp.msf`)
- `msenames.csv.gz`: the name history, with share and exchange codes (`crsp.msenames`)
- `msedelist.csv.gz`: delisting returns and codes (`crsp.msedelist`)
- `msf_v2_2024on.csv.gz`: the CIZ (v2) monthly file from 2024 on (`crsp.msf_v2`), used for 2025

**Ken French data library.** Download these from the [data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) into `raw/french/`, keeping the zip file names:

- `F-F_Research_Data_Factors_CSV.zip`: the monthly market excess return and the T-bill rate
- `F-F_Research_Data_Factors_daily_CSV.zip`: daily factors, for the market variance forecast
- `10_Portfolios_Prior_12_2_Daily_CSV.zip`: daily momentum deciles, for the WML variance forecast

## How to run

```
pip install pandas numpy statsmodels matplotlib wrds
python pull_crsp.py        # once; asks for your WRDS login
python build_momentum.py
python analysis.py
```

Each script is also split into `# %%` cells, so it can be run cell by cell in the VS Code Interactive Window. It was tested with Python 3.14, pandas 2.3, NumPy 2.4, statsmodels 0.15 and Matplotlib 3.10.

## Construction

The full rulebook is at the top of `build_momentum.py`. In short:

- **Universe:** common shares (share code 10 or 11) on the NYSE, Amex and Nasdaq.
- **Signal:** the cumulative return from t-12 through t-2, with at least 8 of the 11 monthly returns.
- **Portfolios:** deciles on all-firm breakpoints, value-weighted by market cap at the end of t-1. WML is decile 10 minus decile 1.
- **Bear market:** the cumulative market return over the previous 24 months is negative.
- **Dynamic strategy:** the weight is the forecast mean of WML over its forecast variance, scaled to 19% annual volatility. The mean forecast comes from an expanding-window regression of WML on the bear indicator times the 126-day market variance. The variance forecast is the 126-day realized variance of daily WML.

## Where this departs from DM16

- **Delisting returns** are compounded with the month's regular return. Missing performance-related delisting returns are set to -30% (NYSE and Amex) or -55% (Nasdaq), following Shumway (1997) and Shumway and Warther (1999). Setting `apply_shumway_fill = False` leaves the results essentially unchanged.
- **Name records** are matched to returns by month, not by exact date. An exact-date match silently drops the delisting month for most delisted stocks.
- **Daily WML** for the variance forecast comes from Ken French's daily momentum deciles, which use NYSE breakpoints. The monthly portfolios use all-firm breakpoints.
- **The in-sample dynamic strategy** uses realized variance only. DM16 also use a GARCH forecast.
- **2025** comes from CRSP's CIZ (v2) file, filtered to match the legacy universe.

## Reference

Daniel, Kent, and Tobias J. Moskowitz, 2016, Momentum crashes, *Journal of Financial Economics* 122, 221–247.
