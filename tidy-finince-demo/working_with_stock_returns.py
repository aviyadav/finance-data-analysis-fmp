"""
Working with Stock Returns - Tidy Finance with Python
Based on: https://www.tidy-finance.org/chapters/working-with-stock-returns.html

This module provides a complete Python implementation covering all sections:
1. Downloading Data (Single asset Yahoo Finance data)
2. Computing Returns (Percentage changes, Value-at-Risk quantile, summary stats, annual aggregation)
3. Scaling Up the Analysis (Index constituents, multi-asset data, grouped statistics)
4. Different Frequencies (Monthly return compounding, faceted comparative histograms)
5. Other Forms of Data Aggregation (Dollar trading volume, time series & volume persistence)
6. Exercises (Solutions to Exercises 1 through 5)
"""

import os
import sys
from datetime import date
from typing import List, Optional, Sequence, Union
import warnings

# Suppress known external third-party deprecation/future warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Ensure UTF-8 output encoding across platforms (especially Windows terminals)
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

import numpy as np
import polars as pl
import tidyfinance as tf
from mizani.formatters import percent_format
from plotnine import (
    aes,
    facet_wrap,
    geom_abline,
    geom_histogram,
    geom_line,
    geom_point,
    geom_smooth,
    geom_vline,
    ggplot,
    labs,
    scale_x_continuous,
    scale_x_date,
    scale_y_continuous,
    theme,
    theme_minimal,
    theme_set,
)

# Configure tidyfinance backend and default plotting theme
tf.set_backend("polars")
theme_set(theme_minimal())

# Create output directory for generated figures
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_plots")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==============================================================================
# SECTION 1: DOWNLOADING DATA
# ==============================================================================
def download_stock_prices(
    symbol: str = "AAPL",
    start_date: str = "2000-01-01",
    end_date: str = "2024-12-31",
) -> pl.DataFrame:
    """
    Download daily stock market data from Yahoo Finance via tidyfinance.

    Returns a Polars DataFrame with columns:
    symbol, date, volume, open, low, high, close, adjusted_close
    """
    prices = tf.download_data(
        domain="Stock Prices",
        symbols=symbol,
        start_date=start_date,
        end_date=end_date,
    )
    return prices


def plot_stock_prices(
    prices: pl.DataFrame,
    symbol: str = "AAPL",
    save_filename: Optional[str] = "apple_prices.png",
) -> ggplot:
    """
    Visualize the time series of adjusted closing prices for a single stock.
    """
    filtered_prices = prices.filter(pl.col("symbol") == symbol) if "symbol" in prices.columns else prices

    fig = (
        ggplot(filtered_prices, aes(y="adjusted_close", x="date"))
        + geom_line()
        + labs(
            x="",
            y="Adjusted Close (USD)",
            title=f"{symbol} stock prices between beginning of 2000 and end of 2024",
        )
    )

    if save_filename:
        filepath = os.path.join(OUTPUT_DIR, save_filename)
        fig.save(filepath, width=8, height=5, verbose=False)
        print(f"[Saved] {filepath}")

    return fig


# ==============================================================================
# SECTION 2: COMPUTING RETURNS
# ==============================================================================
def compute_daily_returns(prices: pl.DataFrame) -> pl.DataFrame:
    """
    Compute daily returns r_t = p_t / p_{t-1} - 1 from adjusted close prices.
    Drops the initial null return observation.
    """
    returns = (
        prices.sort("date")
        .with_columns(ret=pl.col("adjusted_close").pct_change())
        .select("symbol", "date", "ret")
        .drop_nulls("ret")
    )
    return returns


def plot_returns_distribution(
    returns: pl.DataFrame,
    symbol: str = "AAPL",
    quantile_prob: float = 0.05,
    save_filename: Optional[str] = "apple_returns_hist.png",
) -> ggplot:
    """
    Visualize distribution of daily returns in a histogram with the 5% historical quantile (VaR proxy).
    """
    filtered_returns = returns.filter(pl.col("symbol") == symbol) if "symbol" in returns.columns else returns
    quantile_val = filtered_returns["ret"].quantile(quantile_prob)

    fig = (
        ggplot(filtered_returns, aes(x="ret"))
        + geom_histogram(bins=100)
        + geom_vline(aes(xintercept=quantile_val), linetype="dashed")
        + labs(
            x="Daily Return",
            y="Count",
            title=f"Distribution of daily {symbol} stock returns",
        )
        + scale_x_continuous(labels=percent_format())
    )

    if save_filename:
        filepath = os.path.join(OUTPUT_DIR, save_filename)
        fig.save(filepath, width=8, height=5, verbose=False)
        print(f"[Saved] {filepath}")

    return fig


def compute_return_summary_statistics(returns: pl.DataFrame) -> pl.DataFrame:
    """
    Compute overall summary statistics (count, mean, std, min, 25%, 50%, 75%, max) for returns.
    """
    return returns.select("ret").describe()


def compute_annual_summary_statistics(returns: pl.DataFrame) -> pl.DataFrame:
    """
    Compute return summary statistics grouped by year.
    """
    annual_summary = (
        returns.group_by(pl.col("date").dt.year().alias("year"))
        .agg(
            count=pl.len(),
            mean=pl.col("ret").mean(),
            std=pl.col("ret").std(),
            min=pl.col("ret").min(),
            q25=pl.col("ret").quantile(0.25),
            median=pl.col("ret").median(),
            q75=pl.col("ret").quantile(0.75),
            max=pl.col("ret").max(),
        )
        .sort("year")
        .with_columns(pl.col(pl.Float64).round(4))
    )
    return annual_summary


# ==============================================================================
# SECTION 3: SCALING UP THE ANALYSIS (MULTI-ASSET & DOW JONES)
# ==============================================================================
def download_dow_jones_constituents() -> pl.DataFrame:
    """
    Download constituents of the Dow Jones Industrial Average index.
    """
    return tf.download_data(
        domain="Index Constituents",
        index="Dow Jones Industrial Average",
    )


def download_multi_stock_prices(
    symbols: Sequence[str],
    start_date: str = "2000-01-01",
    end_date: str = "2024-12-31",
) -> pl.DataFrame:
    """
    Download daily prices for multiple symbols from Yahoo Finance.
    """
    return tf.download_data(
        domain="Stock Prices",
        symbols=list(symbols),
        start_date=start_date,
        end_date=end_date,
    )


def plot_multi_stock_prices(
    prices_daily: pl.DataFrame,
    save_filename: Optional[str] = "dow_jones_prices.png",
) -> ggplot:
    """
    Plot time series of adjusted closing prices for all constituents simultaneously.
    """
    fig = (
        ggplot(prices_daily, aes(y="adjusted_close", x="date", color="symbol"))
        + geom_line()
        + scale_x_date(date_breaks="5 years", date_labels="%Y")
        + labs(
            x="",
            y="Adjusted Close (USD)",
            color="",
            title="Stock prices of Dow Jones index constituents",
        )
        + theme(legend_position="none")
    )

    if save_filename:
        filepath = os.path.join(OUTPUT_DIR, save_filename)
        fig.save(filepath, width=9, height=5, verbose=False)
        print(f"[Saved] {filepath}")

    return fig


def compute_multi_stock_returns(prices_daily: pl.DataFrame) -> pl.DataFrame:
    """
    Compute daily returns for each stock symbol using .over('symbol').
    """
    returns_daily = (
        prices_daily.sort("symbol", "date")
        .with_columns(ret=pl.col("adjusted_close").pct_change().over("symbol"))
        .select("symbol", "date", "ret")
        .drop_nulls("ret")
    )
    return returns_daily


def compute_symbol_summary_statistics(returns_daily: pl.DataFrame) -> pl.DataFrame:
    """
    Compute return summary statistics for each symbol in the dataset.
    """
    summary = (
        returns_daily.group_by("symbol")
        .agg(
            count=pl.len(),
            mean=pl.col("ret").mean(),
            std=pl.col("ret").std(),
            min=pl.col("ret").min(),
            q25=pl.col("ret").quantile(0.25),
            median=pl.col("ret").median(),
            q75=pl.col("ret").quantile(0.75),
            max=pl.col("ret").max(),
        )
        .sort("symbol")
        .with_columns(pl.col(pl.Float64).round(4))
    )
    return summary


# ==============================================================================
# SECTION 4: DIFFERENT FREQUENCIES
# ==============================================================================
def aggregate_monthly_returns(returns_daily: pl.DataFrame) -> pl.DataFrame:
    """
    Aggregate daily returns to monthly compounded returns: (1+r_1)(1+r_2)...(1+r_n) - 1.
    """
    returns_monthly = (
        returns_daily.with_columns(date=pl.col("date").dt.truncate("1mo"))
        .group_by("symbol", "date")
        .agg(ret=(pl.col("ret") + 1).product() - 1)
        .sort("symbol", "date")
    )
    return returns_monthly


def plot_frequency_comparison(
    returns_daily: pl.DataFrame,
    returns_monthly: pl.DataFrame,
    symbol: str = "AAPL",
    save_filename: Optional[str] = "frequency_comparison.png",
) -> ggplot:
    """
    Compare distributions of daily and monthly returns using faceted histograms.
    """
    stock_daily = (
        returns_daily.filter(pl.col("symbol") == symbol)
        .with_columns(frequency=pl.lit("Daily"))
    )
    stock_monthly = (
        returns_monthly.filter(pl.col("symbol") == symbol)
        .with_columns(frequency=pl.lit("Monthly"))
    )
    combined = pl.concat([stock_daily, stock_monthly])

    fig = (
        ggplot(combined, aes(x="ret", fill="frequency"))
        + geom_histogram(position="identity", bins=50)
        + labs(
            x="Return",
            y="Count",
            fill="Frequency",
            title=f"Distribution of {symbol} returns across different frequencies",
        )
        + scale_x_continuous(labels=percent_format())
        + facet_wrap("frequency", scales="free")
        + theme(legend_position="none")
    )

    if save_filename:
        filepath = os.path.join(OUTPUT_DIR, save_filename)
        fig.save(filepath, width=10, height=4.5, verbose=False)
        print(f"[Saved] {filepath}")

    return fig


# ==============================================================================
# SECTION 5: OTHER FORMS OF DATA AGGREGATION (TRADING VOLUME)
# ==============================================================================
def compute_aggregate_trading_volume(prices_daily: pl.DataFrame) -> pl.DataFrame:
    """
    Compute total daily trading volume across all constituents in Billion USD:
    volume_usd = (shares * adjusted_close) / 1e9
    Includes lagged trading volume for persistence analysis.
    """
    trading_volume = (
        prices_daily.with_columns(
            trading_volume=(pl.col("volume") * pl.col("adjusted_close")) / 1e9
        )
        .group_by("date")
        .agg(pl.col("trading_volume").sum())
        .sort("date")
        .with_columns(trading_volume_lag=pl.col("trading_volume").shift(1))
    )
    return trading_volume


def plot_trading_volume(
    trading_volume: pl.DataFrame,
    save_filename: Optional[str] = "aggregate_trading_volume.png",
) -> ggplot:
    """
    Plot time series of aggregate daily trading volume in billion USD.
    """
    fig = (
        ggplot(trading_volume, aes(x="date", y="trading_volume"))
        + geom_line()
        + scale_x_date(date_breaks="5 years", date_labels="%Y")
        + labs(
            x="",
            y="Trading Volume (Billion USD)",
            title="Aggregate daily trading volume of Dow Jones index constituents",
        )
    )

    if save_filename:
        filepath = os.path.join(OUTPUT_DIR, save_filename)
        fig.save(filepath, width=8, height=4.5, verbose=False)
        print(f"[Saved] {filepath}")

    return fig


def plot_volume_persistence(
    trading_volume: pl.DataFrame,
    save_filename: Optional[str] = "volume_persistence.png",
) -> ggplot:
    """
    Plot daily volume vs lagged volume with a 45-degree dashed reference line (slope=1, intercept=0).
    """
    clean_volume = trading_volume.drop_nulls(["trading_volume_lag", "trading_volume"])

    fig = (
        ggplot(clean_volume, aes(x="trading_volume_lag", y="trading_volume"))
        + geom_point(alpha=0.4)
        + geom_abline(aes(intercept=0, slope=1), linetype="dashed", color="red")
        + labs(
            x="Previous day aggregate trading volume (Billion USD)",
            y="Aggregate trading volume (Billion USD)",
            title="Persistence in daily trading volume of Dow Jones index constituents",
        )
    )

    if save_filename:
        filepath = os.path.join(OUTPUT_DIR, save_filename)
        fig.save(filepath, width=7, height=6, verbose=False)
        print(f"[Saved] {filepath}")

    return fig


# ==============================================================================
# SECTION 6: EXERCISES SOLUTIONS
# ==============================================================================

def exercise_1_unadjusted_vs_adjusted(
    symbol: str = "NVDA",
    start_date: str = "2018-01-01",
    end_date: str = "2024-12-31",
    save_filename: Optional[str] = "ex1_unadjusted_vs_adjusted.png",
) -> tuple[pl.DataFrame, ggplot]:
    """
    Exercise 1:
    Download daily prices for a stock (e.g. NVDA), plot two time series of un-adjusted
    and adjusted closing prices, and explain visible differences.
    """
    prices = tf.download_data(
        domain="Stock Prices",
        symbols=symbol,
        start_date=start_date,
        end_date=end_date,
    )

    # Melt / unpivot close and adjusted_close for plotting
    plot_df = (
        prices.select("date", "close", "adjusted_close")
        .unpivot(
            index="date",
            on=["close", "adjusted_close"],
            variable_name="price_type",
            value_name="price",
        )
        .with_columns(
            price_type=pl.col("price_type").replace({
                "close": "Unadjusted Close",
                "adjusted_close": "Adjusted Close",
            })
        )
    )

    fig = (
        ggplot(plot_df, aes(x="date", y="price", color="price_type"))
        + geom_line()
        + labs(
            x="",
            y="Price (USD)",
            color="Price Series",
            title=f"Exercise 1: {symbol} Unadjusted vs Adjusted Closing Prices",
            subtitle="Differences arise due to corporate actions (stock splits & dividend payments)",
        )
        + theme(legend_position="top")
    )

    if save_filename:
        filepath = os.path.join(OUTPUT_DIR, save_filename)
        fig.save(filepath, width=9, height=5, verbose=False)
        print(f"[Saved] {filepath}")

    explanation = (
        f"Explanation for {symbol}:\n"
        "- Unadjusted Close shows raw historical quotes traded on the exchange.\n"
        "- Adjusted Close retroactively factors in stock splits (e.g., 4:1 in 2021, 10:1 in 2024 for NVDA) "
        "and cash dividends so that continuous percentage returns match true buy-and-hold shareholder returns."
    )
    print(explanation)

    return prices, fig


def exercise_2_distribution_and_stats(
    symbol: str = "MSFT",
    start_date: str = "2000-01-01",
    end_date: str = "2024-12-31",
    save_filename: Optional[str] = "ex2_returns_distribution.png",
) -> tuple[pl.DataFrame, ggplot]:
    """
    Exercise 2:
    Compute daily net returns for an asset of choice, visualize the distribution in a 100-bin histogram
    with a red dashed vertical line at the 5% quantile, and compute summary statistics.
    """
    prices = tf.download_data(
        domain="Stock Prices",
        symbols=symbol,
        start_date=start_date,
        end_date=end_date,
    )
    returns = compute_daily_returns(prices)
    q05 = returns["ret"].quantile(0.05)

    fig = (
        ggplot(returns, aes(x="ret"))
        + geom_histogram(bins=100, fill="#2b5c8f", color="white", alpha=0.8)
        + geom_vline(aes(xintercept=q05), linetype="dashed", color="red", size=1)
        + labs(
            x="Daily Net Return",
            y="Frequency",
            title=f"Exercise 2: Distribution of Daily Returns for {symbol}",
            subtitle=f"Red dashed line marks the 5% historical quantile: {q05:.2%}",
        )
        + scale_x_continuous(labels=percent_format())
    )

    if save_filename:
        filepath = os.path.join(OUTPUT_DIR, save_filename)
        fig.save(filepath, width=8, height=5, verbose=False)
        print(f"[Saved] {filepath}")

    stats = (
        returns.select(
            mean=pl.col("ret").mean(),
            std=pl.col("ret").std(),
            min=pl.col("ret").min(),
            max=pl.col("ret").max(),
            median=pl.col("ret").median(),
            q05=pl.col("ret").quantile(0.05),
        )
        .with_columns(pl.all().round(5))
    )
    print(f"\nSummary statistics for {symbol} daily returns:")
    print(stats)

    return stats, fig


def exercise_3_generalize_multi_asset(
    symbols: Optional[List[str]] = None,
    start_date: str = "2020-01-01",
    end_date: str = "2024-12-31",
    save_filename: Optional[str] = "ex3_multi_asset_prices.png",
) -> tuple[pl.DataFrame, pl.DataFrame, ggplot]:
    """
    Exercise 3:
    Generalize the workflow for an arbitrary list of symbols.
    Automates data download, price time series plotting, and return summary statistics calculation.
    """
    if symbols is None:
        symbols = ["AAPL", "MMM", "BA"]

    prices_daily = download_multi_stock_prices(symbols, start_date=start_date, end_date=end_date)
    returns_daily = compute_multi_stock_returns(prices_daily)

    # Plot multi-asset prices
    fig = (
        ggplot(prices_daily, aes(x="date", y="adjusted_close", color="symbol"))
        + geom_line()
        + scale_x_date(date_breaks="1 year", date_labels="%Y")
        + labs(
            x="",
            y="Adjusted Close (USD)",
            color="Asset",
            title=f"Exercise 3: Price Trajectory for {', '.join(symbols)}",
        )
        + theme(legend_position="top")
    )

    if save_filename:
        filepath = os.path.join(OUTPUT_DIR, save_filename)
        fig.save(filepath, width=9, height=5, verbose=False)
        print(f"[Saved] {filepath}")

    summary = compute_symbol_summary_statistics(returns_daily)
    print(f"\nSummary statistics for symbols {symbols}:")
    print(summary)

    return prices_daily, summary, fig


def exercise_4_determine_annualization_factor(
    dates: Union[pl.Series, Sequence[Union[date, str]]],
) -> int:
    """
    Exercise 4:
    Function taking a sequence/Series of return dates as input, determines the sampling frequency
    (daily, weekly, monthly, quarterly, annual), and returns the corresponding annualization factor.

    Annualization factors:
    - Daily (trading days): ~252
    - Weekly: 52
    - Monthly: 12
    - Quarterly: 4
    - Annual: 1
    """
    if isinstance(dates, (list, tuple)):
        dates = pl.Series("date", dates)

    # Cast string dates to Date dtype if necessary
    if dates.dtype == pl.String:
        dates = dates.str.to_date()

    sorted_dates = dates.sort()
    diffs = sorted_dates.diff().drop_nulls()

    if diffs.len() == 0:
        raise ValueError("At least two distinct dates are required to determine frequency.")

    # Calculate median day delta between successive observations
    if diffs.dtype == pl.Duration:
        median_days = float(diffs.dt.total_days().median())
    else:
        median_days = float(diffs.median())

    if median_days <= 4:
        return 252  # Trading days per year
    elif median_days <= 12:
        return 52   # Weeks per year
    elif median_days <= 45:
        return 12   # Months per year
    elif median_days <= 120:
        return 4    # Quarters per year
    else:
        return 1    # Years per year


def exercise_5_volume_vs_absolute_returns(
    symbol: str = "AAPL",
    start_date: str = "2000-01-01",
    end_date: str = "2024-12-31",
    save_filename: Optional[str] = "ex5_volume_vs_abs_return.png",
) -> tuple[pl.DataFrame, float, ggplot]:
    """
    Exercise 5:
    Analyze whether days with high aggregate trading volume are also days with large absolute returns for AAPL.
    Visualizes volume vs. |ret| using a scatter plot and linear smoothing.
    """
    prices = tf.download_data(
        domain="Stock Prices",
        symbols=symbol,
        start_date=start_date,
        end_date=end_date,
    )

    analysis_df = (
        prices.sort("date")
        .with_columns(
            ret=pl.col("adjusted_close").pct_change(),
            trading_volume=(pl.col("volume") * pl.col("adjusted_close")) / 1e9,
        )
        .drop_nulls(["ret", "trading_volume"])
        .with_columns(abs_ret=pl.col("ret").abs())
    )

    corr = analysis_df.select(
        pl.corr("trading_volume", "abs_ret")
    ).item()

    fig = (
        ggplot(analysis_df, aes(x="trading_volume", y="abs_ret"))
        + geom_point(alpha=0.3, color="#1f77b4", size=1)
        + geom_smooth(method="lm", color="red", size=1.2, se=True)
        + labs(
            x=f"{symbol} Daily Trading Volume (Billion USD)",
            y="Absolute Daily Return |r_t|",
            title=f"Exercise 5: Trading Volume vs Absolute Return for {symbol}",
            subtitle=f"Pearson Correlation: {corr:.3f}",
        )
        + scale_y_continuous(labels=percent_format())
    )

    if save_filename:
        filepath = os.path.join(OUTPUT_DIR, save_filename)
        fig.save(filepath, width=8, height=5, verbose=False)
        print(f"[Saved] {filepath}")

    print(f"\n[Exercise 5] Pearson correlation between daily trading volume and |ret| for {symbol}: {corr:.4f}")
    if corr > 0:
        print("Positive correlation confirms that high-volume trading days tend to accompany large price movements (earnings releases, macro news, volatility shocks).")

    return analysis_df, corr, fig


# ==============================================================================
# MAIN EXECUTION PIPELINE
# ==============================================================================
def main():
    print("=" * 80)
    print("TIDY FINANCE: WORKING WITH STOCK RETURNS - COMPLETE CHAPTER EXECUTION")
    print("=" * 80)

    # 1. Section 1: Downloading Apple Data
    print("\n--- 1. Downloading Data (AAPL) ---")
    apple_prices = download_stock_prices("AAPL", "2000-01-01", "2024-12-31")
    print("AAPL Prices Head:")
    print(apple_prices.head())
    plot_stock_prices(apple_prices, "AAPL")

    # 2. Section 2: Computing Returns
    print("\n--- 2. Computing Returns & Summary Statistics ---")
    apple_returns = compute_daily_returns(apple_prices)
    print("AAPL Returns Head:")
    print(apple_returns.head())
    plot_returns_distribution(apple_returns, "AAPL")

    print("\nOverall AAPL Return Statistics:")
    print(compute_return_summary_statistics(apple_returns))

    print("\nAnnual AAPL Return Statistics (Sample):")
    annual_stats = compute_annual_summary_statistics(apple_returns)
    print(annual_stats.head())

    # 3. Section 3: Scaling Up (Dow Jones Index Constituents)
    print("\n--- 3. Scaling Up Analysis (Dow Jones Index) ---")
    dj_symbols = download_dow_jones_constituents()
    print(f"Downloaded {len(dj_symbols)} Dow Jones constituents.")
    symbol_list = dj_symbols["symbol"].to_list()

    print(f"Downloading historical prices for {len(symbol_list)} symbols...")
    dj_prices = download_multi_stock_prices(symbol_list, "2000-01-01", "2024-12-31")
    plot_multi_stock_prices(dj_prices)

    dj_returns = compute_multi_stock_returns(dj_prices)
    dj_summary = compute_symbol_summary_statistics(dj_returns)
    print("Dow Jones Symbol Return Statistics (Sample):")
    print(dj_summary.head(10))

    # 4. Section 4: Different Frequencies
    print("\n--- 4. Different Frequencies (Daily vs Monthly) ---")
    dj_monthly_returns = aggregate_monthly_returns(dj_returns)
    print("Monthly Returns Head:")
    print(dj_monthly_returns.head())
    plot_frequency_comparison(dj_returns, dj_monthly_returns, "AAPL")

    # 5. Section 5: Other Forms of Aggregation (Trading Volume)
    print("\n--- 5. Other Forms of Data Aggregation (Trading Volume) ---")
    trading_vol = compute_aggregate_trading_volume(dj_prices)
    print("Trading Volume Head:")
    print(trading_vol.head())
    plot_trading_volume(trading_vol)
    plot_volume_persistence(trading_vol)

    # 6. Section 6: Exercises Solutions
    print("\n--- 6. Solutions to Chapter Exercises ---")
    print("\n[Exercise 1: Unadjusted vs Adjusted Prices]")
    exercise_1_unadjusted_vs_adjusted("NVDA", "2018-01-01", "2024-12-31")

    print("\n[Exercise 2: Return Distribution & Statistics]")
    exercise_2_distribution_and_stats("MSFT", "2000-01-01", "2024-12-31")

    print("\n[Exercise 3: Arbitrary Multi-Asset Analysis]")
    exercise_3_generalize_multi_asset(["AAPL", "MMM", "BA"], "2020-01-01", "2024-12-31")

    print("\n[Exercise 4: Annualization Factor Determination]")
    sample_daily = pl.date_range(date(2023, 1, 1), date(2023, 4, 1), eager=True)
    sample_weekly = pl.date_range(date(2022, 1, 1), date(2023, 1, 1), interval="1w", eager=True)
    sample_monthly = pl.date_range(date(2020, 1, 1), date(2023, 1, 1), interval="1mo", eager=True)
    sample_quarterly = pl.date_range(date(2020, 1, 1), date(2023, 1, 1), interval="3mo", eager=True)
    sample_annual = pl.date_range(date(2010, 1, 1), date(2023, 1, 1), interval="1y", eager=True)

    print(f"Daily dates factor:     {exercise_4_determine_annualization_factor(sample_daily)} (Expected: 252)")
    print(f"Weekly dates factor:    {exercise_4_determine_annualization_factor(sample_weekly)} (Expected: 52)")
    print(f"Monthly dates factor:   {exercise_4_determine_annualization_factor(sample_monthly)} (Expected: 12)")
    print(f"Quarterly dates factor: {exercise_4_determine_annualization_factor(sample_quarterly)} (Expected: 4)")
    print(f"Annual dates factor:    {exercise_4_determine_annualization_factor(sample_annual)} (Expected: 1)")

    print("\n[Exercise 5: Trading Volume vs Absolute Returns for AAPL]")
    exercise_5_volume_vs_absolute_returns("AAPL", "2000-01-01", "2024-12-31")

    print("\n" + "=" * 80)
    print("ALL CHAPTER SECTIONS AND EXERCISES COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()
