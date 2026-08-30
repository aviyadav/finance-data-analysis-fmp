# Tidy Finance: Working with Stock Returns

A comprehensive, production-ready Python implementation of the **Working with Stock Returns** chapter from [Tidy Finance](https://www.tidy-finance.org/chapters/working-with-stock-returns.html).

---

## 1. About Tidy Finance

**[Tidy Finance](https://www.tidy-finance.org/)** provides a transparent, opinionated, and reproducible framework for empirical research in financial economics. Originating as an open-source initiative and published textbook, Tidy Finance bridges modern data science paradigms with rigorous quantitative finance methodologies.

### Core Philosophy
* **Tidy Data Principles:** Data sets are structured so that each variable forms a column, each observation forms a row, and each type of observational unit forms a table.
* **Modern High-Performance Stack:** Powered by **Polars** (a lightning-fast DataFrame library written in Rust) for vectorized and grouped data manipulations, paired with **Plotnine** (Python's implementation of the Grammar of Graphics) for elegant, declarative data visualizations.
* **Unified API with `tidyfinance`:** Leverages the `tidyfinance` Python package to interface directly with open and institutional financial data sources (e.g., Yahoo Finance, WRDS, CRSP, Compustat, TRACE, and FRED).

---

## 2. Scope of the Project

This project provides an end-to-end Python implementation covering every concept, statistical method, and exercise from the [Working with Stock Returns](https://www.tidy-finance.org/chapters/working-with-stock-returns.html) chapter:

1. **Automated Market Data Ingestion:** Single-asset and index-wide daily price downloads from Yahoo Finance.
2. **Return Calculations & Risk Metrics:** Simple net return computations, filtering, Value-at-Risk (VaR) 5% quantile estimation, and multi-period summary statistics.
3. **Cross-Sectional Scaling:** Handling all constituents of the Dow Jones Industrial Average with Polars window functions (`.over("symbol")`).
4. **Frequency Conversion & Compounding:** Geometrically compounding daily returns into monthly periods and visualizing distributional shifts across frequencies.
5. **Volume Aggregation & Market Microstructure Insights:** Aggregating dollar trading volume across index constituents and modeling trading volume persistence.
6. **Complete Chapter Exercise Solutions:** Dedicated implementations for all 5 exercises with visual and numerical outputs.

---

## 3. Project Structure

```text
simple-challenges/
├── working_with_stock_returns.py      # Main pipeline & modular functions
├── test_working_with_stock_returns.py # Pytest test suite
├── TF-README.md                       # Comprehensive documentation
├── output_plots/                      # Generated visualization artifacts
│   ├── apple_prices.png
│   ├── apple_returns_hist.png
│   ├── dow_jones_prices.png
│   ├── frequency_comparison.png
│   ├── aggregate_trading_volume.png
│   ├── volume_persistence.png
│   ├── ex1_unadjusted_vs_adjusted.png
│   ├── ex2_returns_distribution.png
│   ├── ex3_multi_asset_prices.png
│   └── ex5_volume_vs_abs_return.png
```

---

## 4. Installation & Environment Setup

### Required Packages
Ensure Python 3.10+ is installed, then install the core dependencies:

```bash
pip install polars tidyfinance plotnine mizani matplotlib pytest
```

### UTF-8 Configuration
The codebase includes automatic stream reconfiguration (`sys.stdout.reconfigure(encoding="utf-8")`) to ensure seamless table rendering on all operating systems (Windows, macOS, and Linux).

---

## 5. Chapter Sections & Implementation Details

### Section 1: Downloading Stock Market Data
* **Function:** `download_stock_prices(symbol, start_date, end_date)`
* **Description:** Downloads daily Open, High, Low, Close, Volume, and Adjusted Close prices via `tidyfinance.download_data(domain="Stock Prices")`.
* **Plot:** `plot_stock_prices()` generates a time series of adjusted prices.

### Section 2: Computing Returns & Statistical Summaries
* **Return Calculation:** 
  $$r_t = \frac{p_t}{p_{t-1}} - 1$$
  Calculated with `pl.col("adjusted_close").pct_change()`.
* **Value-at-Risk (VaR) Proxy:** Computes the historical 5% return quantile $q_{0.05}$ to evaluate tail risk.
* **Summary Statistics:** Evaluates mean, standard deviation, minimum, maximum, median, and interquartile ranges, both for the whole sample and grouped by calendar year (`pl.col("date").dt.year()`).

### Section 3: Scaling Up the Analysis (Dow Jones Index)
* **Index Constituents:** `download_dow_jones_constituents()` dynamically fetches all current index members via `domain="Index Constituents"`.
* **Window Functions:** Computes returns per asset using `.over("symbol")` to prevent return contamination across asset boundaries.
* **Visualization:** Overlays price series for all 30 constituents with standardized date axes.

### Section 4: Different Frequencies & Compounding
* **Geometric Compounding:** Converts daily returns to monthly returns using:
  $$r_{\text{monthly}} = \prod_{t=1}^{T} (1 + r_t) - 1$$
* **Faceted Comparison:** Combines daily and monthly series into a unified Polars DataFrame and uses `facet_wrap("frequency", scales="free")` to contrast frequency distributions.

### Section 5: Other Forms of Aggregation (Trading Volume)
* **Dollar Trading Volume:** 
  $$\text{Volume}_{\text{USD}} = \frac{\text{Volume}_{\text{shares}} \times p_t^{\text{adj}}}{10^9}$$
* **Volume Persistence:** Compares day $t$ volume against day $t-1$ volume with a $45^\circ$ dashed reference line (`geom_abline(intercept=0, slope=1)`), showing that high-volume trading days are typically followed by similarly elevated activity.

---

## 6. Chapter Exercises Solutions

| Exercise | Function | Description |
| :--- | :--- | :--- |
| **Exercise 1** | `exercise_1_unadjusted_vs_adjusted()` | Compares unadjusted (`close`) vs adjusted (`adjusted_close`) prices for `NVDA`. Explains the impact of stock splits (4:1 in 2021, 10:1 in 2024) and dividends on continuous shareholder returns. |
| **Exercise 2** | `exercise_2_distribution_and_stats()` | Computes net daily returns for `MSFT`, creates a 100-bin histogram with a red dashed line for the 5% quantile, and calculates summary metrics. |
| **Exercise 3** | `exercise_3_generalize_multi_asset()` | Generalized multi-asset pipeline accepting arbitrary symbol lists (e.g., `["AAPL", "MMM", "BA"]`), automating data download, multi-line plotting, and summary tables. |
| **Exercise 4** | `exercise_4_determine_annualization_factor()` | Frequency detection function taking a vector of dates and returning the correct annualization factor ($252$ for daily, $52$ for weekly, $12$ for monthly, $4$ for quarterly, $1$ for annual). |
| **Exercise 5** | `exercise_5_volume_vs_absolute_returns()` | Tests the empirical relationship between aggregate trading volume and large absolute returns $|r_t|$ for `AAPL` with scatter plots, linear regression smoothing, and Pearson correlation. |

---

## 7. Execution & Testing

### Running the Full Pipeline
To download data, execute all sections, print summary statistics, and generate all output plots:

```bash
python working_with_stock_returns.py
```

### Running Unit Tests
To verify all numerical calculations, return formulas, annualization logic, and Polars transformations:

```bash
python -m pytest test_working_with_stock_returns.py
```

---

## 8. Summary of Generated Visualizations

All generated plots are saved to the `output_plots/` directory:

1. `apple_prices.png`: Apple historical adjusted closing price time series (2000–2024).
2. `apple_returns_hist.png`: Apple daily return distribution histogram with 5% VaR threshold line.
3. `dow_jones_prices.png`: Price trajectories of all Dow Jones Index constituents.
4. `frequency_comparison.png`: Side-by-side faceted comparison of daily vs. monthly Apple returns.
5. `aggregate_trading_volume.png`: Total daily trading volume of the Dow Jones index in Billion USD.
6. `volume_persistence.png`: Scatter plot of trading volume persistence against lagged volume.
7. `ex1_unadjusted_vs_adjusted.png`: Exercise 1 comparison of unadjusted vs. adjusted stock prices for NVDA.
8. `ex2_returns_distribution.png`: Exercise 2 distribution of daily returns for MSFT with 5% quantile.
9. `ex3_multi_asset_prices.png`: Exercise 3 multi-asset price trajectory for arbitrary stock lists.
10. `ex5_volume_vs_abs_return.png`: Exercise 5 trading volume vs. absolute daily returns $|r_t|$ for AAPL.
