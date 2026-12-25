
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Website configuration
st.set_page_config(
    page_title="Stock Market Price Prediction",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Stock Market Price Prediction Using Machine Learning")
st.write("Analyse historical stock prices and predict the next trading day's closing price.")

# Sidebar
st.sidebar.header("Stock Selection")

companies = {
    "TCS": "TCS.NS",
    "Infosys": "INFY.NS",
    "Reliance": "RELIANCE.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "Apple": "AAPL",
    "Microsoft": "MSFT",
    "Google": "GOOGL"
}

company = st.sidebar.selectbox(
    "Choose Company",
    list(companies.keys())
)

period = st.sidebar.selectbox(
    "Historical Data Period",
    ["2y", "5y", "10y"],
    index=1
)

@st.cache_data(ttl=3600)
def get_stock_data(symbol, period):
    data = yf.download(
        symbol,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        return pd.DataFrame()

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    return data.dropna()

# Download stock data
if st.sidebar.button("Analyse Stock"):
    st.cache_data.clear()

try:
    data = get_stock_data(companies[company], period)

    if data.empty:
        st.error("No stock data available. Please try another company.")
        st.stop()

    # Prepare features
    data["MA_5"] = data["Close"].rolling(5).mean()
    data["MA_20"] = data["Close"].rolling(20).mean()
    data["Target"] = data["Close"].shift(-1)

    features = [
        "Open", "High", "Low", "Close",
        "Volume", "MA_5", "MA_20"
    ]

    latest_features = data[features].dropna().iloc[[-1]]

    training_data = data.dropna()

    X = training_data[features]
    y = training_data["Target"]

    if len(X) < 100:
        st.error("Not enough historical data to train the model.")
        st.stop()

    # Chronological training and testing
    split = int(len(X) * 0.8)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]
    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    # Train Machine Learning model
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    with st.spinner("Training Machine Learning model..."):
        model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)
    next_price = model.predict(latest_features)[0]

    # Evaluation
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    st.subheader(f"{company} Stock Analysis")

    # Metrics
    col1, col2, col3 = st.columns(3)

    col1.metric("Latest Closing Price", f"{data['Close'].iloc[-1]:.2f}")
    col2.metric("Predicted Next Close", f"{next_price:.2f}")
    col3.metric(
        "Estimated Change",
        f"{next_price - data['Close'].iloc[-1]:.2f}"
    )

    st.caption("Prices are shown in the stock's trading currency.")

    # Historical chart
    st.subheader("Historical Stock Prices")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=data.index,
        y=data["Close"],
        mode="lines",
        name="Closing Price"
    ))

    fig.add_trace(go.Scatter(
        x=data.index,
        y=data["MA_20"],
        mode="lines",
        name="20-Day Moving Average"
    ))

    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Stock Price",
        template="plotly_white",
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)

    # Actual vs predicted
    st.subheader("Actual vs Predicted Prices")

    comparison = pd.DataFrame({
        "Actual Price": y_test,
        "Predicted Price": predictions
    }, index=y_test.index)

    chart = go.Figure()

    chart.add_trace(go.Scatter(
        x=comparison.index,
        y=comparison["Actual Price"],
        name="Actual Price"
    ))

    chart.add_trace(go.Scatter(
        x=comparison.index,
        y=comparison["Predicted Price"],
        name="Predicted Price"
    ))

    chart.update_layout(
        template="plotly_white",
        height=400
    )

    st.plotly_chart(chart, use_container_width=True)

    # Model evaluation
    st.subheader("Machine Learning Model Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric("MAE", f"{mae:.3f}")
    c2.metric("RMSE", f"{rmse:.3f}")
    c3.metric("R² Score", f"{r2:.3f}")

    # Download report
    st.subheader("Download Prediction Report")

    report = comparison.to_csv().encode("utf-8")

    st.download_button(
        "Download CSV Report",
        report,
        file_name="stock_prediction_report.csv",
        mime="text/csv"
    )

    st.warning(
        "Disclaimer: Predictions are machine learning estimates, "
        "not guaranteed market outcomes or financial advice."
    )

except Exception as e:
    st.error(f"An error occurred: {e}")
