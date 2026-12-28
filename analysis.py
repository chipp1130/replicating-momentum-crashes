# %% [0] Load the monthly file from build_momentum.py
import re
import zipfile
from io import StringIO
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import statsmodels.api as sm

code_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path(".")
output_dir = code_dir / "output"
french_dir = code_dir / "raw" / "french"

momentum_monthly = pd.read_csv(output_dir / "momentum_monthly.csv")
momentum_monthly["year_month"] = pd.PeriodIndex(momentum_monthly["year_month"], freq="M")
momentum_monthly = momentum_monthly.set_index("year_month")
momentum_monthly.columns = [int(column) if column.isdigit() else column
                            for column in momentum_monthly.columns]

# %% [1] Bear-market regressions (DM16 Table 3)
# Bear market: cumulative market return over t-24 to t-1 below zero. Up market: Mkt-RF > 0.
momentum_monthly["total_market_return"] = momentum_monthly["Mkt-RF"] + momentum_monthly["RF"]
momentum_monthly["bear_market"] = (
    np.log1p(momentum_monthly["total_market_return"]).shift(1).rolling(24).sum() < 0
).astype(int)
momentum_monthly["up_market"] = (momentum_monthly["Mkt-RF"] > 0).astype(int)

regression_specs = {
    "(1)": ["market_excess_return"],
    "(2)": ["bear_market", "market_excess_return", "bear_x_market"],
    "(3)": ["bear_market", "market_excess_return", "bear_x_market", "bear_x_up_x_market"],
    "(4)": ["market_excess_return", "bear_x_market", "bear_x_up_x_market"],
}
coefficient_rows = [  # (label, regressor, scale); alphas in % per month as in DM16
    ("alpha_0", "const", 100),
    ("alpha_B", "bear_market", 100),
    ("beta_0", "market_excess_return", 1),
    ("beta_B", "bear_x_market", 1),
    ("beta_BU", "bear_x_up_x_market", 1),
]
dm16_table3 = {  # p. 229: (coefficient, t-stat)
    "(1)": {"alpha_0": (1.852, 7.3), "beta_0": (-0.576, -12.5), "adj_r2": 0.130},
    "(2)": {"alpha_0": (1.976, 7.7), "alpha_B": (-2.040, -3.4), "beta_0": (-0.032, -0.5),
            "beta_B": (-1.131, -13.4), "adj_r2": 0.269},
    "(3)": {"alpha_0": (1.976, 7.8), "alpha_B": (0.583, 0.7), "beta_0": (-0.032, -0.6),
            "beta_B": (-0.661, -5.0), "beta_BU": (-0.815, -4.5), "adj_r2": 0.283},
    "(4)": {"alpha_0": (2.030, 8.4), "beta_0": (-0.034, -0.6), "beta_B": (-0.708, -6.1),
            "beta_BU": (-0.727, -5.6), "adj_r2": 0.283},
}

def fit_table3(sample):
    """The four Table 3 regressions on one period."""
    sample = sample.assign(market_excess_return=sample["Mkt-RF"])
    sample["bear_x_market"] = sample["bear_market"] * sample["market_excess_return"]
    sample["bear_x_up_x_market"] = sample["bear_market"] * sample["up_market"] * sample["market_excess_return"]
    return {spec: sm.OLS(sample["WML"], sm.add_constant(sample[regressors])).fit()
            for spec, regressors in regression_specs.items()}

in_sample = momentum_monthly.loc["1927-01":"2013-03"]
table3_in_sample = fit_table3(in_sample)

# %% [2] Out of sample (2013:04-2025:12)
publication_month = "2016-09"  # DM16 went online on 1 Sep 2016

out_of_sample = momentum_monthly.loc["2013-04":"2025-12"]
table3_out_of_sample = fit_table3(out_of_sample)

# %% [3] Dynamic strategy (DM16 Section 4)
def load_french_daily_block(zip_path):
    """First block of a Ken French daily CSV zip, in decimals."""
    with zipfile.ZipFile(zip_path) as french_zip:
        lines = french_zip.read(french_zip.namelist()[0]).decode("latin1").splitlines()
    header_index = next(i for i, line in enumerate(lines)
                        if line.strip().startswith(",") and len(line.split(",")) > 2)
    data_lines = [lines[header_index]]
    for line in lines[header_index + 1:]:
        if not line.strip()[:8].isdigit():
            break
        data_lines.append(line)
    block = pd.read_csv(StringIO("\n".join(data_lines)), index_col=0)
    block.columns = [column.strip() for column in block.columns]
    block.index = pd.to_datetime(block.index.astype(str), format="%Y%m%d")
    return block.where(block > -99.9) / 100.0  # -99.99 means missing

daily_factors = load_french_daily_block(french_dir / "F-F_Research_Data_Factors_daily_CSV.zip")
daily_momentum = load_french_daily_block(french_dir / "10_Portfolios_Prior_12_2_Daily_CSV.zip")

# Weight = mean forecast / variance forecast, both known at the end of t-1.
# Daily WML comes from Ken French, so it uses NYSE breakpoints.
daily_market_return = daily_factors["Mkt-RF"] + daily_factors["RF"]
daily_wml_return = daily_momentum["Hi PRIOR"] - daily_momentum["Lo PRIOR"]

market_variance_126d = daily_market_return.rolling(126).var()
wml_variance_126d = daily_wml_return.rolling(126).var()

strategies = momentum_monthly[["WML", "bear_market"]].copy()
strategies["market_variance"] = (
    market_variance_126d.groupby(market_variance_126d.index.to_period("M")).last().shift(1)
)
strategies["wml_variance"] = (
    wml_variance_126d.groupby(wml_variance_126d.index.to_period("M")).last().shift(1)
)
strategies["bear_x_market_variance"] = strategies["bear_market"] * strategies["market_variance"]
strategies = strategies.loc["1927-07":"2025-12"]

# Out-of-sample mean forecast: fit on the months before t, predict t
mean_forecast_out_of_sample = pd.Series(index=strategies.index, dtype=float)
for month_position in range(1, len(strategies)):
    training_window = strategies.iloc[:month_position].dropna(subset=["WML", "bear_x_market_variance"])
    if training_window.empty:
        continue
    forecast_variable_history = training_window["bear_x_market_variance"]
    if (forecast_variable_history == 0).all():  # no bear month until 1930:10
        mean_forecast_out_of_sample.iloc[month_position] = training_window["WML"].mean()
    else:
        expanding_fit = sm.OLS(training_window["WML"],
                               sm.add_constant(forecast_variable_history, has_constant="add")).fit()
        forecast_variable_now = strategies["bear_x_market_variance"].iloc[month_position]
        mean_forecast_out_of_sample.iloc[month_position] = (
            expanding_fit.params["const"]
            + expanding_fit.params["bear_x_market_variance"] * forecast_variable_now
        )

# In-sample mean forecast: one fit over 1927:07-2013:03
in_sample_training = strategies.loc["1927-07":"2013-03"].dropna(subset=["WML", "bear_x_market_variance"])
in_sample_fit = sm.OLS(in_sample_training["WML"],
                       sm.add_constant(in_sample_training["bear_x_market_variance"], has_constant="add")).fit()
mean_forecast_in_sample = (in_sample_fit.params["const"]
                           + in_sample_fit.params["bear_x_market_variance"] * strategies["bear_x_market_variance"])

strategies["static_wml"] = strategies["WML"]
strategies["constant_volatility"] = strategies["WML"] / np.sqrt(strategies["wml_variance"])
strategies["variance_scaled"] = strategies["WML"] / strategies["wml_variance"]
strategies["dynamic_out_of_sample"] = mean_forecast_out_of_sample / strategies["wml_variance"] * strategies["WML"]
strategies["dynamic_in_sample"] = mean_forecast_in_sample / strategies["wml_variance"] * strategies["WML"]

strategy_labels = {
    "static_wml": "WML",
    "constant_volatility": "cvol",
    "variance_scaled": "variance scaled",
    "dynamic_out_of_sample": "dyn, out-of-sample",
    "dynamic_in_sample": "dyn, in-sample",
}
dm16_table7_sharpe = {  # p. 236, 1934:01-2013:03
    "WML": 0.682, "cvol": 1.041, "variance scaled": 1.126,
    "dyn, out-of-sample": 1.194, "dyn, in-sample": 1.202,
}
dm16_table7_appraisal = {  # p. 236, each strategy on the one above it
    "cvol": 0.786, "variance scaled": 0.431, "dyn, out-of-sample": 0.396, "dyn, in-sample": 0.144,
}
evaluation_periods = {
    "1934:01-2013:03": ("1934-01", "2013-03"),
    "2013:04-2025:12": ("2013-04", "2025-12"),
    "2013:04-2016:08": ("2013-04", "2016-08"),
    "2016:09-2025:12": (publication_month, "2025-12"),
}

def annualized_sharpe(monthly_returns):
    """Annualized Sharpe ratio of a zero-investment monthly return series."""
    return monthly_returns.mean() / monthly_returns.std() * np.sqrt(12)

sharpe_table = pd.DataFrame({
    period_label: {
        label: annualized_sharpe(strategies.loc[start:end, column])
        for column, label in strategy_labels.items()
    }
    for period_label, (start, end) in evaluation_periods.items()
}).T

# Appraisal ratios (DM16 Table 7) and spanning alphas (DM16 Table 8), on monthly returns.
# Every strategy is scaled to 19% annual volatility over 1934:01-2013:03 and keeps that scale after.
target_volatility = 0.19
newey_west = {"cov_type": "HAC", "cov_kwds": {"maxlags": 6}}
in_sample_start, in_sample_end = evaluation_periods["1934:01-2013:03"]

scaled_strategies = strategies[list(strategy_labels)].rename(columns=strategy_labels)
scaled_strategies *= target_volatility / (scaled_strategies.loc[in_sample_start:in_sample_end].std() * np.sqrt(12))
scaled_strategies["Mkt"] = momentum_monthly["Mkt-RF"]

def appraisal_ratio(fit):
    """Annualized Treynor-Black appraisal ratio: alpha over residual volatility."""
    return fit.params["const"] / np.sqrt(fit.mse_resid) * np.sqrt(12)

strategy_order = list(strategy_labels.values())
appraisal_table = pd.DataFrame({
    period_label: {
        current: appraisal_ratio(sm.OLS(scaled_strategies.loc[start:end, current],
                                        sm.add_constant(scaled_strategies.loc[start:end, previous])).fit())
        for previous, current in zip(strategy_order, strategy_order[1:])
    }
    for period_label, (start, end) in evaluation_periods.items()
}).T

def spanning_regression(sample, benchmark, period_dummy=None):
    """dyn, out-of-sample on Mkt-RF and a benchmark. With a period dummy, the fit is pooled
    and the dummy's coefficient is the change in alpha from 1934:01-2013:03."""
    regressors = sample[["Mkt", benchmark]]
    if period_dummy is not None:
        regressors = regressors.assign(period=period_dummy, period_x_market=period_dummy * sample["Mkt"],
                                       period_x_benchmark=period_dummy * sample[benchmark])
    return sm.OLS(sample["dyn, out-of-sample"], sm.add_constant(regressors)).fit(**newey_west)

# The two loser rallies the bear signal caught (dyn flat or short)
bear_signal_months = pd.PeriodIndex(["2020-04", "2023-01"], freq="M")

spanning_alphas = {}  # benchmark -> period -> alpha and change, in % per year
for benchmark in ["WML", "cvol"]:
    spanning_alphas[benchmark] = {}
    for period_label, (start, end) in evaluation_periods.items():
        sample = scaled_strategies.loc[start:end]
        fit = spanning_regression(sample, benchmark)
        estimates = {"alpha": fit.params["const"] * 1200, "t(alpha)": fit.tvalues["const"]}
        if benchmark == "WML" and bear_signal_months.isin(sample.index).all():
            excluded_fit = spanning_regression(sample.drop(bear_signal_months), benchmark)
            estimates |= {"alpha excl.": excluded_fit.params["const"] * 1200,
                          "t(alpha excl.)": excluded_fit.tvalues["const"]}
        if start != in_sample_start:
            pooled = pd.concat([scaled_strategies.loc[in_sample_start:in_sample_end], scaled_strategies.loc[start:end]])
            change_fit = spanning_regression(pooled, benchmark, (pooled.index >= pd.Period(start, "M")).astype(int))
            estimates |= {"change": change_fit.params["period"] * 1200, "t(change)": change_fit.tvalues["period"]}
        spanning_alphas[benchmark][period_label] = estimates

# %% [4] Figure 1: $1 invested in 1927:01 (DM16 Fig. 1, extended to 2025:12)
figures_dir = output_dir / "figures"
dm16_end = pd.Period("2013-03", freq="M").to_timestamp("M")

def plot_cumulative_wealth(wealth, series, title, end_label_format, tick_format, path):
    """Log-scale wealth paths with end labels and a line at the end of the DM16 sample."""
    dates = wealth.index.to_timestamp("M")
    fig, ax = plt.subplots(figsize=(10, 6))
    for column, label, color in series:
        ax.plot(dates, wealth[column], color=color, linewidth=1.6)
        ax.annotate(f"{label}: {end_label_format(wealth[column].iloc[-1])}",
                    xy=(dates[-1], wealth[column].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color="#191919")

    ax.axvline(dm16_end, color="0.35", linestyle="--", linewidth=1.2)
    ax.text(dm16_end, 0.97, "DM16 end (2013:03) ", transform=ax.get_xaxis_transform(),
            ha="right", va="top", fontsize=9, color="0.25")

    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=15))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: tick_format(value)))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.xaxis.set_major_locator(mdates.YearLocator(10))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value ($, log scale)")
    ax.grid(True, which="major", axis="y", linestyle=":", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()

def format_dollars(value):
    """$8,194,468 / $24.54 / $0.0024"""
    if value >= 100:
        return f"${value:,.0f}"
    return f"${value:,.2f}" if value >= 0.01 else f"${value:.4f}"

figure1_series = [  # (column, label, color)
    ("RF", "Risk-free", "#666666"),
    ("total_market_return", "Market", "#257de0"),
    (1, "Past losers (decile 1)", "#f47230"),
    (10, "Past winners (decile 10)", "#00b894"),
]

cumulative_wealth = (1.0 + momentum_monthly.loc["1927-01":"2025-12",
                                                [column for column, _, _ in figure1_series]]).cumprod()
plot_cumulative_wealth(
    cumulative_wealth, figure1_series,
    title="Cumulative Value of $1 Invested in January 1927 (1927:01–2025:12)",
    end_label_format=format_dollars,
    tick_format=lambda value: f"${value:,.0f}" if value >= 1 else (f"${value:.2f}" if value >= 0.01 else f"${value:g}"),
    path=figures_dir / "figure1_cumulative_returns.png",
)

# %% [5] Figure 2: static vs dynamic momentum (DM16 Fig. 6A, extended to 2025:12)
# Each strategy is scaled to 19% annual volatility over 1927:07-2013:03, with T-bills added
# back (DM16 Eq. 14). The real-time dynamic strategy has no forecast in 1927:07 and holds T-bills.
figure2_series = [  # (column, label, color)
    ("static_wml", "Static WML", "#257de0"),
    ("constant_volatility", "Constant volatility", "#f47230"),
    ("dynamic_out_of_sample", "Dynamic (real time)", "#00b894"),
]

def format_big_dollars(value):
    """$2.43B / $581M / $282K / $12.34"""
    for threshold, suffix in [(1e9, "B"), (1e6, "M"), (1e3, "K")]:
        if value >= threshold:
            return f"${value / threshold:,.3g}{suffix}"
    return f"${value:,.2f}"

strategy_returns = strategies[[column for column, _, _ in figure2_series]].fillna(0.0)
volatility_scale = target_volatility / (strategy_returns.loc["1927-07":"2013-03"].std() * np.sqrt(12))
scaled_returns = strategy_returns * volatility_scale
cumulative_strategy_wealth = (1.0 + scaled_returns.add(momentum_monthly.loc[scaled_returns.index, "RF"],
                                                       axis=0)).cumprod()

plot_cumulative_wealth(
    cumulative_strategy_wealth, figure2_series,
    title="Static vs Dynamic Momentum, 19% Annualized Volatility (1927:07–2025:12)",
    end_label_format=format_big_dollars,
    tick_format=lambda value: format_big_dollars(value).replace(".00", "") if value >= 1 else f"${value:g}",
    path=figures_dir / "figure2_static_vs_dynamic.png",
)

# %% [6] Tables 1-4
tables_dir = output_dir / "tables"
portfolios = list(range(1, 11)) + ["WML", "Mkt"]

# Table 1: decile, WML and market statistics (DM16 Table 1, p. 224)
table1_formats = {
    "r - rf": "{:.1f}", "sigma": "{:.1f}", "alpha": "{:.1f}", "t(alpha)": "({:.1f})",
    "beta": "{:.2f}", "SR": "{:.2f}", "sk(m)": "{:.2f}",
}
dm16_table1 = pd.DataFrame({
    "r - rf":   [-2.5, 2.9, 2.9, 6.4, 7.1, 7.1, 9.2, 10.4, 11.3, 15.3, 17.9, 7.7],
    "sigma":    [36.5, 30.5, 25.9, 23.2, 21.3, 20.2, 19.5, 19.0, 20.3, 23.7, 30.0, 18.8],
    "alpha":    [-14.7, -7.8, -6.4, -2.1, -0.9, -0.6, 1.8, 3.2, 3.8, 7.5, 22.2, 0.0],
    "t(alpha)": [-6.7, -4.7, -5.3, -2.1, -1.1, -1.0, 2.8, 4.5, 4.3, 5.1, 7.3, np.nan],
    "beta":     [1.61, 1.41, 1.23, 1.13, 1.05, 1.02, 0.98, 0.95, 0.99, 1.03, -0.58, 1.00],
    "SR":       [-0.07, 0.09, 0.11, 0.28, 0.33, 0.35, 0.47, 0.54, 0.56, 0.65, 0.60, 0.41],
    "sk(m)":    [0.09, -0.05, -0.19, 0.21, -0.13, -0.30, -0.55, -0.54, -0.76, -0.82, -4.70, -0.57],
}, index=portfolios).T

def portfolio_statistics(sample):
    """Annualized excess return, volatility, CAPM alpha and beta, Sharpe ratio and skewness."""
    statistics = {}
    for portfolio in portfolios:
        if portfolio == "WML":
            excess_return, log_return = sample["WML"], np.log1p(sample["WML"] + sample["RF"])
        elif portfolio == "Mkt":
            excess_return, log_return = sample["Mkt-RF"], np.log1p(sample["total_market_return"])
        else:
            excess_return, log_return = sample[portfolio] - sample["RF"], np.log1p(sample[portfolio])
        if portfolio == "Mkt":
            alpha, t_alpha, beta = 0.0, np.nan, 1.0
        else:
            capm_fit = sm.OLS(excess_return, sm.add_constant(sample["Mkt-RF"])).fit()
            alpha, t_alpha, beta = (capm_fit.params["const"] * 1200, capm_fit.tvalues["const"],
                                    capm_fit.params["Mkt-RF"])
        statistics[portfolio] = {
            "r - rf": excess_return.mean() * 1200,
            "sigma": excess_return.std() * np.sqrt(12) * 100,
            "alpha": alpha,
            "t(alpha)": t_alpha,
            "beta": beta,
            "SR": excess_return.mean() / excess_return.std() * np.sqrt(12),
            "sk(m)": log_return.skew(),
        }
    return pd.DataFrame(statistics)

def format_rows(table, row_formats):
    """Format each row with its own pattern; missing values become blanks."""
    return pd.DataFrame({row: [row_formats[row].format(value) if pd.notna(value) else "" for value in table.loc[row]]
                         for row in table.index}, index=table.columns).T

table1_panels = {
    "Panel A: This paper, 1927:01–2013:03": format_rows(portfolio_statistics(in_sample), table1_formats),
    "Panel B: DM16 as reported, 1927:01–2013:03": format_rows(dm16_table1, table1_formats),
    "Panel C: Out of sample, 2013:04–2025:12": format_rows(portfolio_statistics(out_of_sample), table1_formats),
}

# Table 2: worst WML months (DM16 Table 2, p. 227)
dm16_table2 = pd.DataFrame(
    [("1932:08", -74.36, -67.77, 36.49), ("1932:07", -60.98, -74.91, 33.63), ("2001:01", -49.19, 10.74, 3.66),
     ("2009:04", -45.52, -40.62, 10.20), ("1939:09", -43.83, -21.46, 16.97), ("1933:04", -43.14, -59.00, 38.14),
     ("2009:03", -42.28, -44.90, 8.97), ("2002:11", -37.04, -36.23, 6.08), ("1938:06", -33.36, -27.83, 23.72),
     ("2009:08", -30.54, -27.33, 3.33), ("1931:06", -29.72, -47.59, 13.87), ("1933:05", -28.90, -37.18, 21.42),
     ("2001:11", -25.31, -19.77, 7.71), ("2001:10", -24.98, -16.77, 2.68), ("1974:01", -24.04, -5.67, 0.46)],
    columns=["Month", "WML", "Mkt-2y", "Mkt"], index=pd.RangeIndex(1, 16, name="Rank"),
)
momentum_monthly["market_return_2y"] = np.expm1(
    np.log1p(momentum_monthly["total_market_return"]).shift(1).rolling(24).sum()
)

def worst_wml_months(start, end, count):
    """The worst WML months, with the prior two-year and same-month market returns, in %."""
    worst = momentum_monthly.loc[start:end].nsmallest(count, "WML")
    return pd.DataFrame({
        "Month": worst.index.strftime("%Y:%m"),
        "WML": worst["WML"].values * 100,
        "Mkt-2y": worst["market_return_2y"].values * 100,
        "Mkt": worst["total_market_return"].values * 100,
    }, index=pd.RangeIndex(1, count + 1, name="Rank"))

def format_columns(table, decimals=2):
    """Numbers to fixed decimals; text unchanged."""
    return table.apply(lambda column: column.map(f"{{:.{decimals}f}}".format)
                       if pd.api.types.is_numeric_dtype(column) else column)

table2_panels = {
    "Panel A: 1927:01–2013:03, this paper (left) and DM16 (right)": pd.concat(
        [format_columns(worst_wml_months("1927-01", "2013-03", 15)),
         format_columns(dm16_table2).add_prefix("DM16 ")], axis=1),
    "Panel B: Out of sample, 2013:04–2025:12": format_columns(worst_wml_months("2013-04", "2025-12", 10)),
}

# Table 3: bear-market regressions
table3_terms = ["alpha_0", "alpha_B", "beta_0", "beta_B", "beta_BU"]

def regression_estimates(fitted_models):
    """Same layout as dm16_table3: (coefficient, t-stat) per term, plus adjusted R2."""
    return {
        spec: {**{label: (model.params[regressor] * scale, model.tvalues[regressor])
                  for label, regressor, scale in coefficient_rows if regressor in model.params.index},
               "adj_r2": model.rsquared_adj}
        for spec, model in fitted_models.items()
    }

def format_regression_panel(estimates):
    """Coefficient rows with t-stats in parentheses beneath, then adjusted R2."""
    rows, row_labels = [], []
    for term in table3_terms:
        rows.append([f"{estimates[spec][term][0]:.3f}" if term in estimates[spec] else "" for spec in regression_specs])
        rows.append([f"({estimates[spec][term][1]:.1f})" if term in estimates[spec] else "" for spec in regression_specs])
        row_labels += [term, ""]
    rows.append([f"{estimates[spec]['adj_r2']:.3f}" for spec in regression_specs])
    row_labels.append("Adj. R2")
    return pd.DataFrame(rows, index=row_labels, columns=list(regression_specs))

table3_panels = {
    "Panel A: This paper, 1927:01–2013:03": format_regression_panel(regression_estimates(table3_in_sample)),
    "Panel B: DM16 as reported, 1927:01–2013:03": format_regression_panel(dm16_table3),
    "Panel C: Out of sample, 2013:04–2025:12": format_regression_panel(regression_estimates(table3_out_of_sample)),
}

# Table 4: Sharpe ratios, appraisal ratios and spanning alphas (DM16 Tables 7 and 8)
table4_column_names = {
    "1934:01-2013:03": "This paper, 1934:01–2013:03",
    "2013:04-2025:12": "Out of sample, 2013:04–2025:12",
    "2013:04-2016:08": "Before publication, 2013:04–2016:08",
    "2016:09-2025:12": "After publication, 2016:09–2025:12",
}
dm16_column = "DM16, 1934:01–2013:03"
table4_sharpe = pd.concat([pd.Series(dm16_table7_sharpe, name=dm16_column),
                           sharpe_table.T.rename(columns=table4_column_names)], axis=1)
table4_appraisal = pd.concat([pd.Series(dm16_table7_appraisal, name=dm16_column),
                              appraisal_table.T.rename(columns=table4_column_names)], axis=1)

def format_spanning_panel():
    """Alphas and changes in alpha with t-stats beneath. The DM16 column is blank (their Table 8 is daily)."""
    rows, row_labels = [], []
    for benchmark, estimates in spanning_alphas.items():
        for term, label, pattern in [("alpha", f"alpha on Mkt, {benchmark}", "{:.2f}"), ("t(alpha)", "", "({:.1f})"),
                                     ("alpha excl.", "excl. 2020:04, 2023:01", "{:.2f}"), ("t(alpha excl.)", "", "({:.1f})"),
                                     ("change", "change vs 1934-2013", "{:.2f}"), ("t(change)", "", "({:.1f})")]:
            if not any(term in estimates[period] for period in evaluation_periods):
                continue
            rows.append([""] + [pattern.format(estimates[period][term]) if term in estimates[period] else ""
                                for period in evaluation_periods])
            row_labels.append(label)
    return pd.DataFrame(rows, index=row_labels, columns=table4_sharpe.columns)

table4_panels = {
    "Panel A: Sharpe ratio": table4_sharpe.map("{:.2f}".format),
    "Panel B: Appraisal ratio on the strategy above": table4_appraisal.map("{:.2f}".format),
    "Panel C: Alpha of dyn, out-of-sample (% per year)": format_spanning_panel(),
}

# Write each table as a CSV and as a LaTeX tabular for the paper
latex_labels = {
    "r - rf": r"$r - r_f$", "sigma": r"$\sigma$", "alpha": r"$\alpha$", "t(alpha)": r"$t(\alpha)$",
    "beta": r"$\beta$", "alpha_0": r"$\alpha_0$", "alpha_B": r"$\alpha_B$", "beta_0": r"$\beta_0$",
    "beta_B": r"$\beta_B$", "beta_BU": r"$\beta_{B,U}$", "Adj. R2": r"Adj.\ $R^2$",
    "alpha on Mkt, WML": r"$\alpha$ on Mkt, WML", "alpha on Mkt, cvol": r"$\alpha$ on Mkt, cvol",
    "excl. 2020:04, 2023:01": r"Excl.\ 2020:04, 2023:01", "change vs 1934-2013": r"Change vs.\ 1934--2013",
}

def latex_cell(value):
    """Numbers and t-stats in math mode, so negatives get a real minus sign."""
    value = "" if pd.isna(value) else str(value)
    return f"${value}$" if re.fullmatch(r"\(?-?\d+(\.\d+)?\)?", value) else value

def latex_tabular(table, header_lines, column_spec, relabel=True, column_separation=None):
    """booktabs tabular with an italic heading row for each panel."""
    lines = [] if column_separation is None else [rf"\setlength{{\tabcolsep}}{{{column_separation}}}"]
    lines += [rf"\begin{{tabular}}{{{column_spec}}}", r"\toprule", *header_lines, r"\midrule"]
    column_count = table.shape[1] + 1
    current_panel = None
    for (panel, row_label), row in table.iterrows():
        if panel != current_panel:
            if current_panel is not None:
                lines.append(r"\addlinespace")
            current_panel = panel
            lines.append(rf"\multicolumn{{{column_count}}}{{l}}{{\textit{{{panel.replace('%', chr(92) + '%')}}}}} \\")
        label = latex_labels.get(row_label, row_label) if relabel else str(row_label)
        lines.append(" & ".join([label] + [latex_cell(value) for value in row]) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"

table4_header = [[""], [""], [""]]
for column in table4_sharpe.columns:
    name, period = column.split(", ")
    start, end = period.split("–")
    for header_row, text in zip(table4_header, [name, start + "--", end]):
        header_row.append(text)

tables = {
    1: (table1_panels, "l" + "r" * 12, "3.5pt",
        [r" & \multicolumn{10}{c}{Decile} & & \\ \cmidrule(lr){2-11}",
         " & ".join([""] + [str(portfolio) for portfolio in portfolios]) + r" \\"]),
    2: (table2_panels, "r" + "lrrr" * 2, None,
        [r" & \multicolumn{4}{c}{This paper} & \multicolumn{4}{c}{DM16} \\ \cmidrule(lr){2-5} \cmidrule(lr){6-9}",
         r"Rank & Month & WML & Mkt-2y & Mkt & Month & WML & Mkt-2y & Mkt \\"]),
    3: (table3_panels, "l" + "r" * 4, None, [" & ".join([""] + list(regression_specs)) + r" \\"]),
    4: (table4_panels, "l" + "r" * 5, "5pt", [" & ".join(header_row) + r" \\" for header_row in table4_header]),
}

tables_dir.mkdir(parents=True, exist_ok=True)
for number, (panels, column_spec, column_separation, header_lines) in tables.items():
    stacked = pd.concat(panels, names=["Panel"])
    stacked.to_csv(tables_dir / f"table{number}.csv")
    (tables_dir / f"table{number}.tex").write_text(
        latex_tabular(stacked, header_lines, column_spec, relabel=number != 2, column_separation=column_separation),
        encoding="utf-8")
