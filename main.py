import streamlit as st
import polars as pl
import requests
import plotly.express as px
from PIL import Image

st.set_page_config(page_title="Portfolio Dashboard", layout="wide")
st.title("📊 Investment Portfolio Viewer")

API_KEY = "Your_FinancialModelingPrep_API_Key_Here"

st.sidebar.header("Your Portfolio")
tickers_input = st.sidebar.text_input("Tickers (comma-separated)", value="AAPL, MSFT, GOOGL, NVDA")
shares_input = st.sidebar.text_input("Number of Shares (same order)", value="10, 5, 8, 12")

tickers = [ticker.strip().upper() for ticker in tickers_input.split(",") if ticker.strip()]
shares = [float(share.strip()) for share in shares_input.split(",") if share.strip()]


if len(tickers) != len(shares):
    st.sidebar.error("The number of tickers must match the number of shares.")
    st.stop()

symbols_str = ",".join(tickers)
quote_url = f"https://financialmodelingprep.com/api/v3/quote/{symbols_str}?apikey={API_KEY}"
response = requests.get(quote_url)
quotes = response.json()

# Validate API response
if not isinstance(quotes, list) or len(quotes) == 0:
    st.error("Unable to fetch quote data. Please check your tickers and API key.")
    st.write("API Response:", quotes)  # Debug info
    st.write("Status Code:", response.status_code)
    st.stop()

df_quotes = pl.DataFrame(quotes)

# Check if required columns exist
if 'price' not in df_quotes.columns or 'symbol' not in df_quotes.columns:
    st.error("Invalid data received from API. Please check your API key and tickers.")
    st.stop()

df_quotes = df_quotes.with_columns([
    pl.Series("Shares", shares),
    (pl.col("price") * pl.Series("Shares", shares)).alias("Total Value")
])

st.header("Current Portfolio Value")
total_portfolio_value = df_quotes['Total Value'].sum()
st.metric("Total Portfolio Value (USD)", f"${total_portfolio_value:,.2f}")

for row in df_quotes.iter_rows(named=True):
    st.write(f"**{row['symbol']}**: {row['Shares']} shares × ${row['price']:,.2f} = ${row['Total Value']:,.2f}")

st.subheader("Individual Analysis")
selected_ticker = st.selectbox("Select a Ticker for Detailed Analysis", options=tickers)

historical_url = f"https://financialmodelingprep.com/api/v3/historical-price-full/{selected_ticker}?serietype=line&apikey={API_KEY}"
historical_data = requests.get(historical_url).json()
if 'historical' in historical_data:
    df_historical = pl.DataFrame(historical_data['historical'])
    df_historical = df_historical.with_columns(
        pl.col('date').str.to_date()
    ).sort('date')
    fig_price = px.line(df_historical.to_pandas(), x='date', y='close', title=f"{selected_ticker} Historical Prices")
    st.plotly_chart(fig_price, use_container_width=True)
else:
    st.error("Historical data not available for the selected ticker.")

financials_url = f"https://financialmodelingprep.com/api/v3/financials/income-statement/{selected_ticker}?limit=5&apikey={API_KEY}"
financials_data = requests.get(financials_url).json()
if isinstance(financials_data, list) and len(financials_data) > 0:
    df_financials = pl.DataFrame(financials_data[0]['financials'])
    df_financials = df_financials.reverse()  # Reverse to have most recent first
    df_financials_pd = df_financials.to_pandas()
    fig_financials = px.bar(
        df_financials_pd, 
        x=df_financials_pd['date'].str[:4], 
        y='Revenue',
        labels={'x': 'Year', 'Revenue': 'Revenue (USD)'}, 
        title=f"{selected_ticker} Revenue Over Last 5 Years"
    )
    st.plotly_chart(fig_financials, use_container_width=True)

news_url = f"https://financialmodelingprep.com/api/v3/stock_news?tickers={selected_ticker}&limit=5&apikey={API_KEY}"
news_data = requests.get(news_url).json()

st.subheader(f"Latest News for {selected_ticker}")
if news_data:
    for news in news_data:
        st.markdown(f"- ({news['publishedDate'][:10]}) [{news['title']}]({news['url']}) - *{news['site']}*")
    else:
        st.write("No news articles available.")