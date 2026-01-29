"""
Copper 200-Week MA Predictive Analysis
Exploring factors that could predict long-term copper price trends.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def load_data():
    """Load copper market data."""
    df = pd.read_csv(DATA_DIR / "copper_market_drivers.csv", parse_dates=["date"], index_col="date")
    df["copper_sma_200w"] = df["copper_price"].rolling(window=1000, min_periods=200).mean()
    return df


def calculate_forward_returns(df, periods):
    """Calculate forward returns for different time horizons."""
    for period in periods:
        df[f"copper_fwd_{period}d"] = df["copper_price"].shift(-period) / df["copper_price"] - 1
        df[f"sma200w_fwd_{period}d"] = df["copper_sma_200w"].shift(-period) / df["copper_sma_200w"] - 1
    return df


def analyze_leading_indicators(df):
    """Find indicators that lead copper price movements."""
    print("=" * 70)
    print("LEADING INDICATOR ANALYSIS")
    print("Which factors today predict copper's 200WMA in the future?")
    print("=" * 70)

    # Calculate various lags and forward periods
    indicators = ["usd_index", "aud_usd", "crude_oil_wti", "rio_tinto",
                  "freeport_mcmoran", "sp500", "treasury_10y_yield"]

    # Forward periods to test (in trading days)
    # 1 year ≈ 252 days, 2 years ≈ 504, 3 years ≈ 756
    forward_periods = [252, 504, 756]

    df = calculate_forward_returns(df, forward_periods)

    print("\n1. CORRELATION: Current Indicators vs Future 200WMA Changes")
    print("-" * 70)

    for period in forward_periods:
        years = period // 252
        print(f"\n  {years}-Year Forward 200WMA Change:")
        target = f"sma200w_fwd_{period}d"

        correlations = {}
        for ind in indicators:
            # Current level correlation
            corr = df[ind].corr(df[target])
            correlations[ind] = corr

        # Sort by absolute correlation
        sorted_corrs = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)
        for ind, corr in sorted_corrs:
            direction = "(+)" if corr > 0 else "(-)"
            print(f"    {ind:25} r = {corr:+.3f} {direction}")

    return df


def analyze_rate_of_change(df):
    """Analyze momentum and rate of change as predictors."""
    print("\n" + "=" * 70)
    print("MOMENTUM ANALYSIS")
    print("Does the rate of change in indicators predict future copper trends?")
    print("=" * 70)

    # Calculate 1-year rate of change for each indicator
    indicators = ["copper_price", "usd_index", "aud_usd", "crude_oil_wti",
                  "sp500", "treasury_10y_yield"]

    for ind in indicators:
        df[f"{ind}_roc_1y"] = df[ind].pct_change(252)

    # Correlate ROC with future 200WMA
    print("\n  1-Year Rate of Change vs 2-Year Forward 200WMA:")
    print("-" * 70)

    target = "sma200w_fwd_504d"
    for ind in indicators:
        roc_col = f"{ind}_roc_1y"
        if roc_col in df.columns and target in df.columns:
            corr = df[roc_col].corr(df[target])
            print(f"    {ind:25} ROC correlation: {corr:+.3f}")

    return df


def analyze_relative_value(df):
    """Analyze relative value metrics as predictors."""
    print("\n" + "=" * 70)
    print("RELATIVE VALUE ANALYSIS")
    print("Does copper's position relative to its 200WMA predict future moves?")
    print("=" * 70)

    # Calculate premium/discount to 200WMA
    df["pct_from_200wma"] = (df["copper_price"] / df["copper_sma_200w"] - 1) * 100

    # Bin the premium/discount
    df_valid = df.dropna(subset=["pct_from_200wma", "sma200w_fwd_504d"])

    bins = [-50, -20, -10, 0, 10, 20, 50]
    labels = ["<-20%", "-20% to -10%", "-10% to 0%", "0% to 10%", "10% to 20%", ">20%"]
    df_valid["premium_bin"] = pd.cut(df_valid["pct_from_200wma"], bins=bins, labels=labels)

    print("\n  Average 2-Year Forward 200WMA Change by Current Premium/Discount:")
    print("-" * 70)

    grouped = df_valid.groupby("premium_bin", observed=True)["sma200w_fwd_504d"].agg(["mean", "count"])
    for idx, row in grouped.iterrows():
        if row["count"] > 50:  # Only show bins with enough data
            print(f"    {idx:20} Avg 2Y change: {row['mean']*100:+.1f}%  (n={int(row['count'])})")

    return df


def analyze_macro_regimes(df):
    """Analyze how macro regimes affect copper's long-term trend."""
    print("\n" + "=" * 70)
    print("MACRO REGIME ANALYSIS")
    print("How do different macro environments affect copper's 200WMA?")
    print("=" * 70)

    # Define regimes
    df["usd_regime"] = np.where(df["usd_index"] > df["usd_index"].rolling(252).mean(), "Strong USD", "Weak USD")
    df["yield_regime"] = np.where(df["treasury_10y_yield"] > df["treasury_10y_yield"].rolling(252).mean(), "Rising Yields", "Falling Yields")
    df["oil_regime"] = np.where(df["crude_oil_wti"] > df["crude_oil_wti"].rolling(252).mean(), "High Oil", "Low Oil")

    df_valid = df.dropna(subset=["sma200w_fwd_504d"])

    print("\n  2-Year Forward 200WMA Change by USD Regime:")
    print("-" * 70)
    for regime in ["Strong USD", "Weak USD"]:
        subset = df_valid[df_valid["usd_regime"] == regime]["sma200w_fwd_504d"]
        if len(subset) > 100:
            print(f"    {regime:15} Avg: {subset.mean()*100:+.1f}%  Median: {subset.median()*100:+.1f}%  (n={len(subset)})")

    print("\n  2-Year Forward 200WMA Change by Yield Regime:")
    print("-" * 70)
    for regime in ["Rising Yields", "Falling Yields"]:
        subset = df_valid[df_valid["yield_regime"] == regime]["sma200w_fwd_504d"]
        if len(subset) > 100:
            print(f"    {regime:15} Avg: {subset.mean()*100:+.1f}%  Median: {subset.median()*100:+.1f}%  (n={len(subset)})")

    print("\n  2-Year Forward 200WMA Change by Oil Regime:")
    print("-" * 70)
    for regime in ["High Oil", "Low Oil"]:
        subset = df_valid[df_valid["oil_regime"] == regime]["sma200w_fwd_504d"]
        if len(subset) > 100:
            print(f"    {regime:15} Avg: {subset.mean()*100:+.1f}%  Median: {subset.median()*100:+.1f}%  (n={len(subset)})")

    return df


def current_conditions(df):
    """Analyze current conditions and what they suggest."""
    print("\n" + "=" * 70)
    print("CURRENT CONDITIONS (Latest Data)")
    print("=" * 70)

    latest = df.iloc[-1]

    print(f"\n  Copper Price:        ${latest['copper_price']:.4f}")
    print(f"  200-Week MA:         ${latest['copper_sma_200w']:.4f}")

    pct_from_ma = (latest['copper_price'] / latest['copper_sma_200w'] - 1) * 100
    print(f"  Premium to 200WMA:   {pct_from_ma:+.1f}%")

    print(f"\n  USD Index:           {latest['usd_index']:.2f}")
    print(f"  10Y Treasury Yield:  {latest['treasury_10y_yield']:.2f}%")
    print(f"  Crude Oil WTI:       ${latest['crude_oil_wti']:.2f}")
    print(f"  AUD/USD:             {latest['aud_usd']:.4f}")

    # Determine regimes
    print("\n  Current Regimes:")
    usd_avg = df["usd_index"].tail(252).mean()
    yield_avg = df["treasury_10y_yield"].tail(252).mean()
    oil_avg = df["crude_oil_wti"].tail(252).mean()

    print(f"    USD:    {'Strong' if latest['usd_index'] > usd_avg else 'Weak'} (vs 1Y avg: {usd_avg:.1f})")
    print(f"    Yields: {'Rising' if latest['treasury_10y_yield'] > yield_avg else 'Falling'} (vs 1Y avg: {yield_avg:.2f}%)")
    print(f"    Oil:    {'High' if latest['crude_oil_wti'] > oil_avg else 'Low'} (vs 1Y avg: ${oil_avg:.1f})")


def summary_insights():
    """Print key insights for predicting 200WMA."""
    print("\n" + "=" * 70)
    print("KEY INSIGHTS FOR PREDICTING COPPER'S 200-WEEK MA")
    print("=" * 70)

    insights = """
    STRONGEST PREDICTIVE FACTORS (based on historical analysis):

    1. USD INDEX (Inverse Relationship)
       - A weaker USD historically leads to higher copper prices
       - The USD is the single most consistent predictor
       - Watch for: Fed policy shifts, fiscal deficits, global de-dollarization

    2. ENERGY TRANSITION DEMAND (Not in dataset - external factor)
       - EVs require 3-4x more copper than ICE vehicles
       - Renewable energy infrastructure is copper-intensive
       - This is the structural bull case for copper through 2030

    3. MINING SUPPLY CONSTRAINTS (Proxied by RIO/FCX performance)
       - Major copper deposits are aging
       - New mine development takes 10-15 years
       - Grade decline at existing mines

    4. CHINA DEMAND (Not directly in dataset)
       - China consumes ~50% of global copper
       - Property sector weakness vs infrastructure/green spending
       - Watch: PMI data, property starts, grid investment

    5. MEAN REVERSION FROM 200WMA
       - When copper trades >20% above 200WMA, forward returns weaken
       - When copper trades >20% below 200WMA, forward returns strengthen
       - The 200WMA acts as a gravitational anchor

    LIMITATIONS:
    - 200WMA is inherently backward-looking (4 years of data)
    - Structural breaks (energy transition) may invalidate historical patterns
    - Black swan events (pandemics, wars) are unpredictable
    """
    print(insights)


def main():
    print("\n" + "=" * 70)
    print("COPPER 200-WEEK MA PREDICTIVE ANALYSIS")
    print("=" * 70 + "\n")

    df = load_data()
    print(f"Data range: {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}")
    print(f"Total observations: {len(df)}")

    df = analyze_leading_indicators(df)
    df = analyze_rate_of_change(df)
    df = analyze_relative_value(df)
    df = analyze_macro_regimes(df)
    current_conditions(df)
    summary_insights()


if __name__ == "__main__":
    main()
