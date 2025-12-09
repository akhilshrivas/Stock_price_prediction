# Stock Price Prediction Using LSTM

This project is a stock price prediction system built using a Long Short-Term Memory (LSTM) neural network. It predicts the next day closing price of a stock using historical price data.

## Project Features

- Uses LSTM deep learning model
- Real-time stock data fetched from Yahoo Finance
- Predicts next day closing price
- Interactive web interface using Streamlit
- Supports multiple stocks like AAPL, TSLA, GOOG

## Technologies Used

- Python
- TensorFlow / Keras
- Pandas
- NumPy
- scikit-learn
- yfinance
- Streamlit
- Matplotlib

## Folder Structure

stock-price-prediction/
app/        - Streamlit web application  
data/       - CSV dataset  
model/      - Trained LSTM models and scalers  
notebooks/  - Jupyter training files  
requirements/ - Dependency file  
README.md   - Project documentation  

## How Model Works

1. Historical stock data is collected.
2. Only closing prices are selected.
3. Data is scaled using MinMaxScaler.
4. Last 100 days prices are used as input.
5. LSTM predicts the next day closing price.

## How to Run the Project

1. Install dependencies:
   pip install -r requirements/requirement.txt

2. Run the Streamlit app:
   cd app  
   streamlit run streamlit_app.py

3. Enter stock ticker and click Predict.

## Important Note

This project is for educational purposes only. Stock market predictions are not guaranteed and should not be used for financial trading decisions.
