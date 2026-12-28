# %% [0] Rulebook: Daniel and Moskowitz (2016) portfolio construction
# [DM16] = the paper, [KD] = Kent Daniel's notes on the DM portfolios,
# [Assumption] = my assumption where both are silent.
#
# 1. Universe: common shares (share code 10 or 11) on the NYSE, Amex or Nasdaq
#    (exchange code 1, 2 or 3) with a valid price and shares outstanding.           [DM16]
# 2. Ranking: cumulative return from t-12 through t-2, skipping t-1 for short-term
#    reversal, with at least 8 of the 11 monthly returns.                            [DM16]
# 3. Breakpoints: all-firm deciles, so each decile holds the same number of stocks.
#    Ken French uses NYSE breakpoints; an NYSE version is kept to compare with his.  [KD]
# 4. Weights: market cap (|prc| x shrout) at the end of t-1, the last value known
#    at formation.                                                          [Assumption]
# 5. Delisting returns: included in the delisting month [KD], as
#    (1 + ret)(1 + dlret) - 1, or dlret alone when ret is missing.         [Assumption]
#    Performance delistings (500, 520-584) with no dlret get -30% on NYSE/Amex and
#    -55% on Nasdaq (Shumway 1997; Shumway and Warther 1999).               [Assumption]
# 6. Market and risk-free rate: the CRSP value-weighted market and the one-month
#    T-bill, both from Ken French's library.                                        [DM16]
# 7. Sample: replication 1927:01-2013:03 (1,035 months), extension to 2025:12.

# %% [1] Load the raw CRSP files
import re
import zipfile
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

code_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path(".")
raw_dir = code_dir / "raw"
french_dir = raw_dir / "french"
output_dir = code_dir / "output"

monthly_stock_file = pd.read_csv(raw_dir / "msf.csv.gz", parse_dates=["date"])
stock_names = pd.read_csv(raw_dir / "msenames.csv.gz", parse_dates=["namedt", "nameendt"])
delistings = pd.read_csv(raw_dir / "msedelist.csv.gz", parse_dates=["dlstdt"])

# %% [2] Universe (rulebook 1)
stocks_with_names = monthly_stock_file.merge(stock_names, on="permno", how="inner")

# Match name records by month. A stock that delists mid-month has a name record that
# ends before the month-end msf date, so an exact-day match would drop its last month.
row_month = stocks_with_names["date"].dt.to_period("M")
name_matched = stocks_with_names[
    (row_month >= stocks_with_names["namedt"].dt.to_period("M")) &
    (row_month <= stocks_with_names["nameendt"].dt.to_period("M"))
].copy()
del stocks_with_names, row_month

# A mid-month name change leaves two records; keep the one in force at month-end
name_matched = (name_matched.sort_values(["permno", "date", "namedt"])
                            .drop_duplicates(["permno", "date"], keep="last"))

universe = name_matched[
    name_matched["shrcd"].isin([10, 11]) &
    name_matched["exchcd"].isin([1, 2, 3])
].reset_index(drop=True)

# %% [3] Add 2025 from the CIZ (v2) file
ciz_file = pd.read_csv(raw_dir / "msf_v2_2024on.csv.gz", parse_dates=["mthcaldt"])

# Same universe as the legacy file: common stock on NYSE/Amex/Nasdaq, regular-way, active
ciz_file = ciz_file[
    (ciz_file["sharetype"] == "NS") &
    (ciz_file["securitytype"] == "EQTY") &
    (ciz_file["securitysubtype"] == "COM") &
    (ciz_file["usincflg"] == "Y") &
    ciz_file["issuertype"].isin(["ACOR", "CORP"]) &
    ciz_file["primaryexch"].isin(["N", "A", "Q"]) &
    (ciz_file["conditionaltype"] == "RW") &
    (ciz_file["tradingstatusflg"] == "A")
].rename(columns={"mthcaldt": "date", "mthret": "ret", "mthprc": "prc"})

# mthret already includes delisting returns
ciz_2025 = ciz_file[ciz_file["date"].dt.year == 2025].copy()
ciz_2025["exchcd"] = ciz_2025["primaryexch"].map({"N": 1, "A": 2, "Q": 3})
ciz_2025["shrcd"] = 11  # already filtered to common stock

shared_columns = [column for column in universe.columns if column in ciz_2025.columns]
universe = (pd.concat([universe, ciz_2025[shared_columns]], ignore_index=True)
              .sort_values(["permno", "date"])
              .reset_index(drop=True))
assert not universe.duplicated(["permno", "date"]).any()

# %% [4] Delisting returns (rulebook 5)
apply_shumway_fill = True

universe["year_month"] = universe["date"].dt.to_period("M")
delistings["year_month"] = delistings["dlstdt"].dt.to_period("M")

stock_months = universe.merge(delistings[["permno", "year_month", "dlret", "dlstcd"]],
                              on=["permno", "year_month"], how="left")
assert len(stock_months) == len(universe)

if apply_shumway_fill:
    performance_delisting = (stock_months["dlstcd"] == 500) | stock_months["dlstcd"].between(520, 584)
    shumway_fill = stock_months["dlret"].isna() & performance_delisting
    stock_months.loc[shumway_fill & stock_months["exchcd"].isin([1, 2]), "dlret"] = -0.30
    stock_months.loc[shumway_fill & (stock_months["exchcd"] == 3), "dlret"] = -0.55

both_returns_present = stock_months["ret"].notna() & stock_months["dlret"].notna()
stock_months["adjusted_return"] = np.where(
    both_returns_present,
    (1 + stock_months["ret"]) * (1 + stock_months["dlret"]) - 1,
    stock_months["ret"].fillna(stock_months["dlret"]),
)

# %% [5] Momentum signal (rulebook 2)
stock_months = stock_months.sort_values(["permno", "date"]).reset_index(drop=True)

# Sum of log returns over t-12..t-2, with at least 8 of the 11 present
with np.errstate(divide="ignore"):  # a -100% return gives -inf, always a stock's last row
    stock_months["log_return"] = np.log1p(stock_months["adjusted_return"])
stock_months["log_return_t12_to_t2"] = stock_months.groupby("permno")["log_return"].transform(
    lambda stock_log_returns: stock_log_returns.shift(2).rolling(11, min_periods=8).sum()
)
stock_months["momentum"] = np.expm1(stock_months["log_return_t12_to_t2"])

# Rows are not always consecutive months. Drop the signal when the window reaches back
# more than 12 months, since it would then include returns from outside t-12..t-2.
stock_months["month_number"] = stock_months["date"].dt.year * 12 + stock_months["date"].dt.month
first_month_number = stock_months.groupby("permno")["month_number"].transform("first")
earliest_window_month = stock_months.groupby("permno")["month_number"].shift(12).fillna(first_month_number)
window_has_gap = stock_months["momentum"].notna() & (stock_months["month_number"] - earliest_window_month > 12)
stock_months.loc[window_has_gap, "momentum"] = np.nan

# %% [6] Market cap at formation (rulebook 4)
stock_months["market_equity"] = stock_months["prc"].abs() * stock_months["shrout"]

# Lag one month, but only if the previous row really is last month
previous_row_is_last_month = (
    stock_months["month_number"] - stock_months.groupby("permno")["month_number"].shift(1) == 1
)
stock_months["lagged_market_equity"] = (stock_months.groupby("permno")["market_equity"].shift(1)
                                                    .where(previous_row_is_last_month))
stock_months["lagged_exchcd"] = (stock_months.groupby("permno")["exchcd"].shift(1)
                                             .where(previous_row_is_last_month))

stock_months["eligible"] = stock_months["momentum"].notna() & (stock_months["lagged_market_equity"] > 0)

# %% [7] Deciles and value-weighted portfolio returns (rulebook 3 and 4)
eligible_stocks = stock_months[stock_months["eligible"]].copy()
decile_quantiles = [i / 10 for i in range(1, 10)]  # np.arange gives 0.30000000000000004

nyse_breakpoints = (eligible_stocks[eligible_stocks["lagged_exchcd"] == 1]
                    .groupby("date")["momentum"].quantile(decile_quantiles).unstack())
all_firm_breakpoints = eligible_stocks.groupby("date")["momentum"].quantile(decile_quantiles).unstack()

def assign_deciles(month_stocks, breakpoints):
    """Decile 1 (losers) to 10 (winners) for one month's stocks."""
    month_breakpoints = breakpoints.loc[month_stocks.name].values  # .name is the group's date
    deciles = np.digitize(month_stocks["momentum"].values, month_breakpoints, right=True) + 1
    return pd.Series(deciles, index=month_stocks.index)

eligible_stocks["decile_nyse"] = eligible_stocks.groupby("date", group_keys=False).apply(
    assign_deciles, breakpoints=nyse_breakpoints, include_groups=False)
eligible_stocks["decile_all_firm"] = eligible_stocks.groupby("date", group_keys=False).apply(
    assign_deciles, breakpoints=all_firm_breakpoints, include_groups=False)

stocks_with_return = eligible_stocks[eligible_stocks["adjusted_return"].notna()].copy()
stocks_with_return["weighted_return"] = stocks_with_return["lagged_market_equity"] * stocks_with_return["adjusted_return"]

def value_weighted_returns(stocks, decile_column):
    """Months x deciles table of value-weighted returns, plus WML = decile 10 - decile 1."""
    by_month_and_decile = stocks.groupby(["date", decile_column], as_index=False).agg(
        weighted_return=("weighted_return", "sum"),
        total_market_equity=("lagged_market_equity", "sum"),
    )
    by_month_and_decile["portfolio_return"] = (by_month_and_decile["weighted_return"]
                                               / by_month_and_decile["total_market_equity"])
    returns_by_decile = by_month_and_decile.pivot(index="date", columns=decile_column, values="portfolio_return")
    returns_by_decile["WML"] = returns_by_decile[10] - returns_by_decile[1]
    return returns_by_decile.reset_index()

portfolios_nyse = value_weighted_returns(stocks_with_return, "decile_nyse")
portfolios_all_firm = value_weighted_returns(stocks_with_return, "decile_all_firm")

# %% [8] Add the market and risk-free rate, then save
def load_french_monthly_block(zip_path):
    """First (monthly) block of a Ken French CSV zip, in decimals."""
    with zipfile.ZipFile(zip_path) as french_zip:
        lines = french_zip.read(french_zip.namelist()[0]).decode("latin1").splitlines()
    header_index = next(
        i for i, line in enumerate(lines)
        if line.strip().startswith(",") and len(line.split(",")) > 2
    )
    data_lines = [lines[header_index]]
    for line in lines[header_index + 1:]:
        first_token = line.strip().split(",")[0].strip()
        if re.fullmatch(r"\d{6}", first_token):
            data_lines.append(line)
        elif len(data_lines) > 1:
            break

    block = pd.read_csv(StringIO("\n".join(data_lines)))
    block.columns = [column.strip() for column in block.columns]
    block = block.rename(columns={block.columns[0]: "yyyymm"})
    block["year_month"] = pd.to_datetime(block["yyyymm"].astype(str), format="%Y%m").dt.to_period("M")
    for column in block.columns.drop(["yyyymm", "year_month"]):
        block[column] = pd.to_numeric(block[column], errors="coerce")
        block.loc[block[column] <= -99.9, column] = np.nan  # -99.99 means missing
        block[column] = block[column] / 100.0
    return block.drop(columns=["yyyymm"])

french_factors = load_french_monthly_block(french_dir / "F-F_Research_Data_Factors_CSV.zip")

all_firm_monthly = portfolios_all_firm.assign(year_month=portfolios_all_firm["date"].dt.to_period("M"))
nyse_monthly = portfolios_nyse.assign(year_month=portfolios_nyse["date"].dt.to_period("M"))

momentum_monthly = (
    all_firm_monthly[["year_month"] + list(range(1, 11)) + ["WML"]]
    .merge(nyse_monthly[["year_month", "WML"]].rename(columns={"WML": "WML_nyse"}), on="year_month")
    .merge(french_factors[["year_month", "Mkt-RF", "RF"]], on="year_month")
    .loc[lambda frame: (frame["year_month"] >= "1927-01") & (frame["year_month"] <= "2025-12")]
    .sort_values("year_month")
    .reset_index(drop=True)
)

# Deciles and WML use all-firm breakpoints; WML_nyse is the Ken French-style version
output_dir.mkdir(exist_ok=True)
momentum_monthly.assign(year_month=momentum_monthly["year_month"].astype(str)).to_csv(
    output_dir / "momentum_monthly.csv", index=False)
