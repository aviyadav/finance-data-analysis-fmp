# Financial Data Analysis - Investment Portfolio Viewer

A Streamlit-based web application for viewing and analyzing investment portfolios using real-time financial data from Financial Modeling Prep API.

## Features

- 📊 Real-time portfolio valuation
- 📈 Historical price charts for individual stocks
- 💰 Revenue analysis over time
- 📰 Latest news for selected tickers
- 🎨 Interactive visualizations with Plotly

## Prerequisites

- Python 3.13 or higher
- [uv](https://github.com/astral-sh/uv) package manager (recommended) or pip
- Financial Modeling Prep API key ([Get free API key](https://financialmodelingprep.com/developer/docs/))

## Installation

### Option 1: Using uv (Recommended)

1. Clone the repository:
```bash
git clone <repository-url>
cd finance-data-analysis-fmp-sample
```

2. Install dependencies:
```bash
uv sync
```

### Option 2: Using pip

1. Clone the repository:
```bash
git clone <repository-url>
cd finance-data-analysis-fmp-sample
```

2. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install streamlit polars requests plotly pyarrow pillow
```

## Configuration

1. Open `main.py` and update the API key:
```python
API_KEY = "your_api_key_here"
```

Alternatively, you can use environment variables by creating a `.env` file:
```bash
FMP_API_KEY=your_api_key_here
```

## Running the Application

### Using uv:
```bash
uv run streamlit run main.py
```

### Using pip:
```bash
streamlit run main.py
```

The application will open in your default web browser at `http://localhost:8501`

## Usage

1. **Add Tickers**: Enter stock symbols (comma-separated) in the sidebar, e.g., `AAPL, MSFT, GOOGL, NVDA`
2. **Set Shares**: Enter the number of shares for each ticker (same order), e.g., `10, 5, 8, 12`
3. **View Portfolio**: See total portfolio value and individual holdings
4. **Analyze Stocks**: Select a ticker from the dropdown to view:
   - Historical price trends
   - Revenue over the last 5 years
   - Latest news articles

## Dependencies

- **streamlit** - Web application framework
- **polars** - Fast DataFrame library for data manipulation
- **requests** - HTTP library for API calls
- **plotly** - Interactive charting library
- **pyarrow** - Columnar data format support
- **pillow** - Image processing library

## Troubleshooting

### API Errors
If you see "Unable to fetch quote data":
- Verify your API key is valid
- Check if you've exceeded the API rate limits (free tier has limitations)
- Ensure ticker symbols are valid

### Installation Issues
If dependencies fail to install:
```bash
# Using uv
uv sync --reinstall

# Using pip
pip install --upgrade pip
pip install -r requirements.txt --force-reinstall
```

## Project Structure

```
finance-data-analysis-fmp-sample/
├── main.py              # Main application file
├── pyproject.toml       # Project configuration and dependencies
└── README.md           # This file
```

## License

This project is for educational purposes.