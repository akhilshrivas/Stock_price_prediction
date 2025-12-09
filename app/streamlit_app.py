import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import pickle
from tensorflow.keras.models import load_model

# ------------------------------
# LOAD MODEL & SCALER
# ------------------------------
model = load_model("../model/lstm_model_new.keras")

with open("../model/scaler_new.pkl", "rb") as f:
    scaler = pickle.load(f)

# ------------------------------
# APP UI
# ------------------------------
st.title("Stock Price Prediction App (LSTM)")

stock = st.text_input(
    "Stock Ticker (Example: AAPL, TSLA, MSFT, TCS.NS, INDIGO.NS, ^NSEI, RELIANCE.NS)",
    "AAPL"
)

# ------------------------------
# PREDICTION BUTTON
# ------------------------------
if st.button("Predict"):

    # Download stock data
    data = yf.download(stock, start="2010-01-01")
    data.reset_index(inplace=True)

    if len(data) < 150:
        st.error("Not enough data to make prediction.")
    else:
        close_data = data[["Close"]].values

        # ------------------------------
        # SCALE DATA
        # ------------------------------
        scaled_data = scaler.transform(close_data)

        # ------------------------------
        # NEXT DAY PREDICTION
        # ------------------------------
        last_100 = scaled_data[-100:].reshape(1, 100, 1)
        next_day_pred = model.predict(last_100)
        next_day_price = scaler.inverse_transform(next_day_pred)[0][0]

        # ------------------------------
        # YESTERDAY PREDICTION
        # ------------------------------
        yesterday_input = scaled_data[-101:-1].reshape(1, 100, 1)
        yesterday_pred = model.predict(yesterday_input)
        yesterday_pred_price = scaler.inverse_transform(yesterday_pred)[0][0]

        actual_yesterday_price = close_data[-1][0]

        # ------------------------------
        # RMSE + ACCURACY
        # ------------------------------
        rmse = np.sqrt((actual_yesterday_price - yesterday_pred_price) ** 2)
        accuracy = max(0, 100 - (rmse / actual_yesterday_price) * 100)

        # ------------------------------
        # DISPLAY RESULTS
        # ------------------------------
        st.subheader("Prediction Results")

        st.success(f"Predicted Next Trading Day Price: ₹ {next_day_price:.2f}")
        st.info(f"Predicted Yesterday Price: ₹ {yesterday_pred_price:.2f}")
        st.warning(f"Actual Yesterday Market Price: ₹ {actual_yesterday_price:.2f}")

        error = abs(actual_yesterday_price - yesterday_pred_price)
        st.write(f"Yesterday Prediction Error: ₹ {error:.2f}")

        st.info(f"Model RMSE Score: ₹ {rmse:.4f}")
        st.success(f"Prediction Accuracy: {accuracy:.2f} %")

        # ------------------------------
        # CONFIDENCE INTERVAL
        # ------------------------------
        lower_bound = next_day_price * 0.98
        upper_bound = next_day_price * 1.02

        st.subheader("Prediction Confidence Range")
        st.write(f"Lower Bound: ₹ {lower_bound:.2f}")
        st.write(f"Predicted Price: ₹ {next_day_price:.2f}")
        st.write(f"Upper Bound: ₹ {upper_bound:.2f}")
        st.info("The confidence range indicates possible price variation.")

        # ------------------------------
        # PRICE CHART (FIXED)
        # ------------------------------
        st.subheader("Stock Closing Price Chart")


# ✅ Fix for MultiIndex columns from Yahoo Finance
        if isinstance(data.columns, pd.MultiIndex):
           data.columns = data.columns.get_level_values(0)

        if "Close" in data.columns:
           chart_data = data[["Date", "Close"]].dropna()
        chart_data = chart_data.set_index("Date")
        st.line_chart(chart_data)
else:
        st.error("Close price data not available for this stock.")


        # ------------------------------
        # DISCLAIMER
        # ------------------------------
        st.markdown("---")
        st.warning("""
Disclaimer:
This application is built for educational and research purposes only.
Stock market predictions are inherently uncertain and depend on multiple
real-world factors such as news, global economy, and investor behavior.
This model should NOT be used for actual trading or financial decisions.
""")
        st.markdown("Developed by Akhil Shrivas")
