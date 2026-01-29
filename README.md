# Copper Price Dashboard

An interactive dashboard for analyzing copper market drivers and forecasting the 200-week moving average through 2031.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.45+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Features

### Price Analysis
- 20 years of historical copper futures data (2006-2026)
- Multiple moving averages (50-day, 200-week, custom)
- 30-day rolling volatility index
- Price and returns distribution charts

### Indicator Comparison
- Normalized overlay comparison with market indicators
- Correlation scatter plots with trendlines
- Supported indicators:
  - USD Index (DX-Y.NYB)
  - AUD/USD exchange rate
  - Crude Oil WTI (CL=F)
  - Rio Tinto (RIO)
  - Freeport-McMoRan (FCX)
  - S&P 500 (^GSPC)
  - 10-Year Treasury Yield (^TNX)

### Correlation Matrix
- Full correlation heatmap
- Ranked correlation coefficients with copper

### 5-Year Forecast Model
- Interactive scenario sliders (Bull/Base/Bear cases)
- 200-week MA projections through 2031
- Simulated price paths
- Feature importance analysis
- Key driver summary (bullish/bearish factors)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/tomj1daniels/copper-dashboard.git
cd copper-dashboard
```

2. Install dependencies:
```bash
pip install streamlit plotly pandas numpy yfinance scikit-learn statsmodels
```

3. Generate the data:
```bash
python src/copper_data_generator.py
```

4. Run the dashboard:
```bash
streamlit run src/copper_dashboard.py
```

5. Open http://localhost:8501 in your browser.

## Project Structure

```
copper-dashboard/
├── README.md
├── .gitignore
├── data/
│   └── copper_market_drivers.csv    # Generated data (git-ignored)
└── src/
    ├── copper_dashboard.py          # Main Streamlit dashboard
    ├── copper_data_generator.py     # Data fetching script
    └── copper_analysis.py           # Predictive analysis utilities
```

## Data Sources

All data is fetched from Yahoo Finance via the `yfinance` library:

| Ticker | Description |
|--------|-------------|
| HG=F | Copper Futures |
| DX-Y.NYB | US Dollar Index |
| AUDUSD=X | AUD/USD Exchange Rate |
| CL=F | Crude Oil WTI Futures |
| RIO | Rio Tinto PLC |
| FCX | Freeport-McMoRan Inc |
| ^GSPC | S&P 500 Index |
| ^TNX | 10-Year Treasury Yield |

## Key Insights

### 200-Week Moving Average
The 200-week MA serves as a long-term trend indicator:
- **Price above 200WMA** = Long-term uptrend
- **Price below 200WMA** = Long-term downtrend

### Predictive Factors
Based on historical analysis, the strongest predictors of copper's long-term trend are:
1. **Mining stocks** (Rio Tinto, Freeport) - Leading indicators
2. **USD Index** - Inverse relationship
3. **S&P 500** - Global growth proxy
4. **Energy transition demand** - Structural tailwind (EVs, renewables)

## Usage

### Refreshing Data
To update with the latest market data:
```bash
python src/copper_data_generator.py
```

### Running Analysis
To run the standalone predictive analysis:
```bash
python src/copper_analysis.py
```

## Screenshots

The dashboard includes five main tabs:
1. **Price Analysis** - Historical prices with technical indicators
2. **Indicator Comparison** - Normalized comparisons and correlations
3. **Correlation Matrix** - Heatmap of all variable correlations
4. **Forecast** - 5-year scenario projections
5. **Data Table** - Raw data with export functionality

## License

MIT License - feel free to use and modify for your own analysis.

## Disclaimer

This dashboard is for informational and educational purposes only. It does not constitute financial advice. Past performance does not guarantee future results. Always conduct your own research before making investment decisions.
