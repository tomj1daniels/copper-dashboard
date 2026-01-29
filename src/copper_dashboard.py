"""
Copper Price Dashboard
Interactive visualization of copper market drivers and indicators.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Page configuration
st.set_page_config(
    page_title="Copper Market Dashboard",
    page_icon="🔶",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_data
def load_data():
    """Load and prepare the copper market data."""
    df = pd.read_csv(DATA_DIR / "copper_market_drivers.csv", parse_dates=["date"], index_col="date")

    # Calculate 200-week MA (200 weeks * 5 trading days = 1000 days)
    df["copper_sma_200w"] = df["copper_price"].rolling(window=1000, min_periods=200).mean()

    return df


def calculate_correlations(df):
    """Calculate correlation matrix."""
    return df.corr()


def main():
    # Header
    st.title("🔶 Copper Price Dashboard")
    st.markdown("*Analyzing copper market drivers and price dynamics*")

    # Load data
    try:
        df = load_data()
    except FileNotFoundError:
        st.error("Data file not found. Please run copper_data_generator.py first.")
        return

    # Sidebar filters
    st.sidebar.header("📊 Dashboard Controls")

    # Date range filter
    min_date = df.index.min().date()
    max_date = df.index.max().date()

    date_range = st.sidebar.date_input(
        "Select Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    if len(date_range) == 2:
        start_date, end_date = date_range
        mask = (df.index.date >= start_date) & (df.index.date <= end_date)
        df_filtered = df[mask]
    else:
        df_filtered = df

    # Moving average period selector
    ma_period = st.sidebar.slider("Moving Average Period (days)", 5, 100, 20)

    # Indicator selection for comparison
    available_indicators = {
        "usd_index": "USD Index",
        "aud_usd": "AUD/USD",
        "crude_oil_wti": "Crude Oil WTI",
        "rio_tinto": "Rio Tinto",
        "freeport_mcmoran": "Freeport-McMoRan",
        "sp500": "S&P 500",
        "treasury_10y_yield": "10Y Treasury Yield"
    }

    selected_indicators = st.sidebar.multiselect(
        "Compare Indicators",
        options=list(available_indicators.keys()),
        default=["usd_index", "crude_oil_wti"],
        format_func=lambda x: available_indicators[x]
    )

    # Key Metrics Row
    st.markdown("---")
    col1, col2, col3, col4, col5, col6 = st.columns(6)

    current_price = df_filtered["copper_price"].iloc[-1]
    prev_price = df_filtered["copper_price"].iloc[-2] if len(df_filtered) > 1 else current_price
    price_change = ((current_price - prev_price) / prev_price) * 100

    col1.metric(
        "Current Copper Price",
        f"${current_price:.4f}",
        f"{price_change:+.2f}%"
    )

    col2.metric(
        "30-Day Volatility",
        f"{df_filtered['copper_volatility_30d'].iloc[-1]:.4f}",
        f"{df_filtered['copper_volatility_30d'].iloc[-1] - df_filtered['copper_volatility_30d'].iloc[-30]:.4f}" if len(df_filtered) > 30 else "N/A"
    )

    col3.metric(
        "50-Day SMA",
        f"${df_filtered['copper_sma_50d'].iloc[-1]:.4f}"
    )

    # 200-Week MA and Trend Status
    sma_200w = df_filtered["copper_sma_200w"].iloc[-1]
    if pd.notna(sma_200w):
        pct_from_200w = ((current_price - sma_200w) / sma_200w) * 100
        trend_status = "UPTREND" if current_price > sma_200w else "DOWNTREND"
        col4.metric(
            "200-Week MA",
            f"${sma_200w:.4f}",
            f"{pct_from_200w:+.1f}% ({trend_status})",
            delta_color="normal" if current_price > sma_200w else "inverse"
        )
    else:
        col4.metric("200-Week MA", "N/A", "Insufficient data")

    period_high = df_filtered["copper_price"].max()
    period_low = df_filtered["copper_price"].min()

    col5.metric("Period High", f"${period_high:.4f}")
    col6.metric("Period Low", f"${period_low:.4f}")

    # Main Charts
    st.markdown("---")

    # Tab layout for different views
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Price Analysis",
        "🔄 Indicator Comparison",
        "📊 Correlation Matrix",
        "📋 Data Table"
    ])

    with tab1:
        st.subheader("Copper Price with Technical Indicators")

        # Create subplot with secondary y-axis for volatility
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.1,
            row_heights=[0.7, 0.3],
            subplot_titles=("Copper Price & Moving Averages", "Volatility Index")
        )

        # Copper price
        fig.add_trace(
            go.Scatter(
                x=df_filtered.index,
                y=df_filtered["copper_price"],
                name="Copper Price",
                line=dict(color="#B87333", width=2)
            ),
            row=1, col=1
        )

        # 50-day SMA (pre-calculated)
        fig.add_trace(
            go.Scatter(
                x=df_filtered.index,
                y=df_filtered["copper_sma_50d"],
                name="50-Day SMA",
                line=dict(color="#2E86AB", width=1.5, dash="dash")
            ),
            row=1, col=1
        )

        # Custom MA based on slider
        custom_ma = df_filtered["copper_price"].rolling(window=ma_period).mean()
        fig.add_trace(
            go.Scatter(
                x=df_filtered.index,
                y=custom_ma,
                name=f"{ma_period}-Day MA",
                line=dict(color="#A23B72", width=1.5, dash="dot")
            ),
            row=1, col=1
        )

        # 200-Week MA (long-term trend indicator)
        fig.add_trace(
            go.Scatter(
                x=df_filtered.index,
                y=df_filtered["copper_sma_200w"],
                name="200-Week MA",
                line=dict(color="#2ECC71", width=2.5)
            ),
            row=1, col=1
        )

        # Volatility
        fig.add_trace(
            go.Scatter(
                x=df_filtered.index,
                y=df_filtered["copper_volatility_30d"],
                name="30-Day Volatility",
                fill="tozeroy",
                line=dict(color="#F18F01", width=1)
            ),
            row=2, col=1
        )

        fig.update_layout(
            height=600,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        fig.update_yaxes(title_text="Price (USD/lb)", row=1, col=1)
        fig.update_yaxes(title_text="Volatility", row=2, col=1)

        st.plotly_chart(fig, use_container_width=True)

        # Price distribution
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Price Distribution")
            fig_hist = px.histogram(
                df_filtered,
                x="copper_price",
                nbins=50,
                title="Copper Price Distribution",
                color_discrete_sequence=["#B87333"]
            )
            fig_hist.update_layout(
                xaxis_title="Price (USD/lb)",
                yaxis_title="Frequency"
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        with col2:
            st.subheader("Daily Returns Distribution")
            returns = df_filtered["copper_price"].pct_change().dropna() * 100
            fig_returns = px.histogram(
                returns,
                nbins=50,
                title="Daily Returns Distribution (%)",
                color_discrete_sequence=["#2E86AB"]
            )
            fig_returns.update_layout(
                xaxis_title="Daily Return (%)",
                yaxis_title="Frequency"
            )
            st.plotly_chart(fig_returns, use_container_width=True)

    with tab2:
        st.subheader("Copper vs. Market Indicators")

        if selected_indicators:
            # Normalize data for comparison
            df_normalized = df_filtered.copy()
            cols_to_normalize = ["copper_price"] + selected_indicators

            for col in cols_to_normalize:
                df_normalized[f"{col}_norm"] = (
                    (df_normalized[col] - df_normalized[col].min()) /
                    (df_normalized[col].max() - df_normalized[col].min())
                ) * 100

            fig_compare = go.Figure()

            # Add copper
            fig_compare.add_trace(
                go.Scatter(
                    x=df_normalized.index,
                    y=df_normalized["copper_price_norm"],
                    name="Copper Price",
                    line=dict(color="#B87333", width=2)
                )
            )

            # Add selected indicators
            colors = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D", "#3B1F2B", "#95190C", "#610345"]
            for i, indicator in enumerate(selected_indicators):
                fig_compare.add_trace(
                    go.Scatter(
                        x=df_normalized.index,
                        y=df_normalized[f"{indicator}_norm"],
                        name=available_indicators[indicator],
                        line=dict(color=colors[i % len(colors)], width=1.5)
                    )
                )

            fig_compare.update_layout(
                title="Normalized Price Comparison (0-100 scale)",
                height=500,
                hovermode="x unified",
                yaxis_title="Normalized Value",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_compare, use_container_width=True)

            # Individual scatter plots
            st.subheader("Copper Correlation with Individual Indicators")
            cols = st.columns(min(len(selected_indicators), 3))

            for i, indicator in enumerate(selected_indicators):
                with cols[i % 3]:
                    corr = df_filtered["copper_price"].corr(df_filtered[indicator])
                    fig_scatter = px.scatter(
                        df_filtered,
                        x=indicator,
                        y="copper_price",
                        title=f"vs {available_indicators[indicator]} (r={corr:.3f})",
                        trendline="ols",
                        color_discrete_sequence=["#B87333"]
                    )
                    fig_scatter.update_layout(
                        xaxis_title=available_indicators[indicator],
                        yaxis_title="Copper Price",
                        height=350
                    )
                    st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            st.info("Select indicators from the sidebar to compare with copper price.")

    with tab3:
        st.subheader("Correlation Matrix")

        # Calculate correlations
        corr_matrix = calculate_correlations(df_filtered)

        # Rename columns for display
        display_names = {
            "copper_price": "Copper",
            "usd_index": "USD Index",
            "aud_usd": "AUD/USD",
            "crude_oil_wti": "Crude Oil",
            "rio_tinto": "Rio Tinto",
            "freeport_mcmoran": "Freeport",
            "sp500": "S&P 500",
            "treasury_10y_yield": "10Y Yield",
            "copper_volatility_30d": "Volatility",
            "copper_sma_50d": "50D SMA",
            "copper_sma_200w": "200W MA"
        }

        corr_display = corr_matrix.rename(columns=display_names, index=display_names)

        fig_corr = px.imshow(
            corr_display,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Correlation Heatmap"
        )
        fig_corr.update_layout(height=600)
        st.plotly_chart(fig_corr, use_container_width=True)

        # Key correlations with copper
        st.subheader("Key Correlations with Copper Price")
        cols_to_drop = ["copper_price", "copper_sma_50d", "copper_sma_200w"]
        cols_to_drop = [c for c in cols_to_drop if c in corr_matrix.columns]
        copper_corr = corr_matrix["copper_price"].drop(cols_to_drop).sort_values(ascending=False)

        fig_bar = px.bar(
            x=copper_corr.values,
            y=[display_names.get(x, x) for x in copper_corr.index],
            orientation="h",
            title="Correlation Coefficients with Copper Price",
            color=copper_corr.values,
            color_continuous_scale="RdBu_r",
            range_color=[-1, 1]
        )
        fig_bar.update_layout(
            xaxis_title="Correlation Coefficient",
            yaxis_title="",
            height=400,
            showlegend=False
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with tab4:
        st.subheader("Raw Data")

        # Summary statistics
        st.markdown("**Summary Statistics**")
        st.dataframe(df_filtered.describe(), use_container_width=True)

        st.markdown("**Recent Data**")
        st.dataframe(
            df_filtered.tail(50).sort_index(ascending=False).style.format("{:.4f}"),
            use_container_width=True,
            height=400
        )

        # Download button
        csv = df_filtered.to_csv()
        st.download_button(
            label="📥 Download Filtered Data as CSV",
            data=csv,
            file_name="copper_data_filtered.csv",
            mime="text/csv"
        )

    # Footer
    st.markdown("---")
    st.markdown(
        f"*Data range: {df_filtered.index.min().strftime('%Y-%m-%d')} to "
        f"{df_filtered.index.max().strftime('%Y-%m-%d')} | "
        f"{len(df_filtered):,} trading days | "
        f"Last updated: {df.index.max().strftime('%Y-%m-%d')}*"
    )


if __name__ == "__main__":
    main()
