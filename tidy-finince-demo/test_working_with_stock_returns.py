"""
Unit tests for working_with_stock_returns.py
"""

from datetime import date
import polars as pl
import pytest
from working_with_stock_returns import (
    download_stock_prices,
    plot_stock_prices,
    compute_daily_returns,
    plot_returns_distribution,
    compute_return_summary_statistics,
    compute_annual_summary_statistics,
    compute_multi_stock_returns,
    compute_symbol_summary_statistics,
    aggregate_monthly_returns,
    plot_frequency_comparison,
    compute_aggregate_trading_volume,
    plot_trading_volume,
    plot_volume_persistence,
    exercise_1_unadjusted_vs_adjusted,
    exercise_2_distribution_and_stats,
    exercise_3_generalize_multi_asset,
    exercise_4_determine_annualization_factor,
    exercise_5_volume_vs_absolute_returns,
)


@pytest.fixture
def sample_prices_df():
    """Create a mock multi-stock price dataframe."""
    return pl.DataFrame({
        "symbol": ["AAPL"] * 5 + ["MSFT"] * 5,
        "date": [
            date(2023, 1, 3), date(2023, 1, 4), date(2023, 1, 5), date(2023, 1, 6), date(2023, 1, 9),
            date(2023, 1, 3), date(2023, 1, 4), date(2023, 1, 5), date(2023, 1, 6), date(2023, 1, 9),
        ],
        "volume": [1000000] * 10,
        "open": [150.0, 152.0, 151.0, 153.0, 155.0, 240.0, 242.0, 241.0, 245.0, 248.0],
        "low": [149.0, 151.0, 150.0, 152.0, 154.0, 239.0, 241.0, 240.0, 244.0, 247.0],
        "high": [153.0, 154.0, 153.0, 156.0, 157.0, 243.0, 244.0, 243.0, 247.0, 250.0],
        "close": [152.0, 151.0, 153.0, 155.0, 156.0, 242.0, 241.0, 244.0, 246.0, 249.0],
        "adjusted_close": [150.0, 153.0, 151.5, 154.53, 157.62, 240.0, 244.8, 242.35, 247.2, 252.14],
    })


def test_compute_daily_returns(sample_prices_df):
    aapl_prices = sample_prices_df.filter(pl.col("symbol") == "AAPL")
    returns = compute_daily_returns(aapl_prices)
    assert returns.shape[0] == 4  # 5 rows minus the initial null
    assert "ret" in returns.columns
    # Check first return: 153.0 / 150.0 - 1 = 0.02
    assert pytest.approx(returns["ret"][0], 0.0001) == 0.02


def test_compute_return_summary_statistics(sample_prices_df):
    aapl_prices = sample_prices_df.filter(pl.col("symbol") == "AAPL")
    returns = compute_daily_returns(aapl_prices)
    summary = compute_return_summary_statistics(returns)
    assert "statistic" in summary.columns
    assert "ret" in summary.columns


def test_compute_annual_summary_statistics(sample_prices_df):
    aapl_prices = sample_prices_df.filter(pl.col("symbol") == "AAPL")
    returns = compute_daily_returns(aapl_prices)
    annual_summary = compute_annual_summary_statistics(returns)
    assert "year" in annual_summary.columns
    assert annual_summary["year"][0] == 2023
    assert "mean" in annual_summary.columns


def test_compute_multi_stock_returns(sample_prices_df):
    returns_daily = compute_multi_stock_returns(sample_prices_df)
    assert returns_daily.shape[0] == 8  # 10 rows - 2 initial nulls (one per symbol)
    summary = compute_symbol_summary_statistics(returns_daily)
    assert summary.shape[0] == 2
    assert set(summary["symbol"].to_list()) == {"AAPL", "MSFT"}


def test_aggregate_monthly_returns(sample_prices_df):
    returns_daily = compute_multi_stock_returns(sample_prices_df)
    monthly_returns = aggregate_monthly_returns(returns_daily)
    assert monthly_returns.shape[0] == 2  # 1 month for each symbol


def test_compute_aggregate_trading_volume(sample_prices_df):
    trading_volume = compute_aggregate_trading_volume(sample_prices_df)
    assert "trading_volume" in trading_volume.columns
    assert "trading_volume_lag" in trading_volume.columns
    assert trading_volume.shape[0] == 5  # 5 distinct dates


def test_exercise_4_determine_annualization_factor():
    daily_dates = pl.date_range(date(2023, 1, 1), date(2023, 3, 1), eager=True)
    weekly_dates = pl.date_range(date(2022, 1, 1), date(2023, 1, 1), interval="1w", eager=True)
    monthly_dates = pl.date_range(date(2020, 1, 1), date(2023, 1, 1), interval="1mo", eager=True)
    quarterly_dates = pl.date_range(date(2020, 1, 1), date(2023, 1, 1), interval="3mo", eager=True)
    annual_dates = pl.date_range(date(2010, 1, 1), date(2023, 1, 1), interval="1y", eager=True)

    assert exercise_4_determine_annualization_factor(daily_dates) == 252
    assert exercise_4_determine_annualization_factor(weekly_dates) == 52
    assert exercise_4_determine_annualization_factor(monthly_dates) == 12
    assert exercise_4_determine_annualization_factor(quarterly_dates) == 4
    assert exercise_4_determine_annualization_factor(annual_dates) == 1

    # Test with string dates list
    str_monthly = ["2023-01-01", "2023-02-01", "2023-03-01", "2023-04-01"]
    assert exercise_4_determine_annualization_factor(str_monthly) == 12

    # Test error handling for too few dates
    with pytest.raises(ValueError):
        exercise_4_determine_annualization_factor([date(2023, 1, 1)])
