"""
Copper Price Dashboard - Data Generator
Fetches 20 years of daily historical data and creates derived features.
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def fetch_copper_market_data():
    """Fetch historical data for copper and related market indicators."""

    # Define date range (20 years for proper 200-week MA calculation)
    end_date = datetime.today()
    start_date = end_date - timedelta(days=20 * 365)

    # Define tickers and their clean names
    tickers = {
        "HG=F": "copper_price",
        "DX-Y.NYB": "usd_index",
        "AUDUSD=X": "aud_usd",
        "CL=F": "crude_oil_wti",
        "RIO": "rio_tinto",
        "FCX": "freeport_mcmoran",
        "BHP": "bhp_group",
        "^GSPC": "sp500",
        "^TNX": "treasury_10y_yield",
        "VALE": "vale_iron_ore",
    }

    print("Fetching data from Yahoo Finance...")
    print(f"Date range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}\n")

    # Fetch all tickers
    dfs = {}
    for ticker, clean_name in tickers.items():
        print(f"  Fetching {ticker} -> {clean_name}")
        try:
            data = yf.download(ticker, start=start_date, end=end_date, progress=False)
            if not data.empty:
                # Extract closing price only
                # Handle both single and multi-level column formats
                if isinstance(data.columns, pd.MultiIndex):
                    dfs[clean_name] = data["Close"].iloc[:, 0]
                else:
                    dfs[clean_name] = data["Close"]
            else:
                print(f"    Warning: No data returned for {ticker}")
        except Exception as e:
            print(f"    Error fetching {ticker}: {e}")

    # Combine all series into a single DataFrame
    df = pd.DataFrame(dfs)

    # Ensure index is named 'date' and is a proper DatetimeIndex
    df.index.name = "date"

    print(f"\nRaw data shape: {df.shape}")

    return df


def engineer_features(df):
    """Add derived features: volatility index and price momentum."""

    print("\nEngineering features...")

    # Volatility Index: 30-day rolling standard deviation of copper prices
    df["copper_volatility_30d"] = df["copper_price"].rolling(window=30).std()
    print("  Added: copper_volatility_30d (30-day rolling std)")

    # Price Momentum: 50-day Simple Moving Average
    df["copper_sma_50d"] = df["copper_price"].rolling(window=50).mean()
    print("  Added: copper_sma_50d (50-day SMA)")

    return df


def clean_data(df):
    """Align data and handle missing values."""

    print("\nCleaning data...")

    # Forward-fill missing values (weekends/holidays)
    initial_nulls = df.isnull().sum().sum()
    df = df.ffill()
    final_nulls = df.isnull().sum().sum()
    print(f"  Forward-filled {initial_nulls - final_nulls} missing values")

    # Drop any remaining rows with NaN (beginning of rolling windows)
    rows_before = len(df)
    df = df.dropna()
    rows_after = len(df)
    print(f"  Dropped {rows_before - rows_after} rows with NaN (rolling window warmup)")

    print(f"\nFinal data shape: {df.shape}")

    return df


def main():
    """Main execution pipeline."""

    print("=" * 60)
    print("COPPER MARKET DRIVERS - DATA GENERATOR")
    print("=" * 60 + "\n")

    # Step 1: Fetch data
    df = fetch_copper_market_data()

    # Step 2: Engineer features
    df = engineer_features(df)

    # Step 3: Clean data
    df = clean_data(df)

    # Step 4: Save to CSV
    DATA_DIR.mkdir(exist_ok=True)
    output_file = DATA_DIR / "copper_market_drivers.csv"
    df.to_csv(output_file)
    print(f"\nSaved to: {output_file}")

    # Step 5: Display first 5 rows for verification
    print("\n" + "=" * 60)
    print("FIRST 5 ROWS:")
    print("=" * 60)
    print(df.head().to_string())

    print("\n" + "=" * 60)
    print("COLUMN SUMMARY:")
    print("=" * 60)
    for col in df.columns:
        print(f"  {col}: {df[col].dtype}")

    print("\nDone!")


if __name__ == "__main__":
    main()
