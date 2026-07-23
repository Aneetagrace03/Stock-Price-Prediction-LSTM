import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from tensorflow.keras.models import load_model

# -------------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------------

st.set_page_config(
    page_title="Stock Price Prediction using LSTM",
    page_icon="📈",
    layout="wide"
)

# -------------------------------------------------------
# TITLE
# -------------------------------------------------------

st.title("📈 Apple Stock Price Prediction using LSTM")

st.markdown("""
This project predicts **Apple's Closing Stock Price**
using a **Long Short-Term Memory (LSTM)** Neural Network.
""")

# -------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------

st.sidebar.title("About Project")

st.sidebar.info(
"""
### Stock Price Prediction

**Algorithm**
- LSTM (Long Short-Term Memory)

**Framework**
- TensorFlow / Keras

**Libraries**
- Streamlit
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib

**Look Back Window**
- 60 Days

**Dataset**
- Apple Stock Price
"""
)

# -------------------------------------------------------
# LOAD DATASET
# -------------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("data/apple_stock.csv")

df = load_data()

# -------------------------------------------------------
# DATASET PREVIEW
# -------------------------------------------------------

st.header("Dataset Preview")

st.dataframe(df.head(10), use_container_width=True)

# -------------------------------------------------------
# DATASET INFORMATION
# -------------------------------------------------------

st.header("Dataset Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

with col3:
    st.metric("Features Used", "Close Price")

# -------------------------------------------------------
# DATASET STATISTICS
# -------------------------------------------------------

st.header("Dataset Statistics")

st.dataframe(df.describe(), use_container_width=True)

# -------------------------------------------------------
# CLOSING PRICE GRAPH
# -------------------------------------------------------

st.header("Historical Closing Price")

fig1, ax1 = plt.subplots(figsize=(14,5))

ax1.plot(df["Close"], linewidth=2)

ax1.set_title("Apple Closing Price")

ax1.set_xlabel("Days")

ax1.set_ylabel("Price (USD)")

ax1.grid(True)

st.pyplot(fig1)

# -------------------------------------------------------
# LOAD MODEL
# -------------------------------------------------------

model = load_model("models/lstm_model.keras")

# -------------------------------------------------------
# PREPARE DATA
# -------------------------------------------------------

close_prices = df[["Close"]]

scaler = MinMaxScaler(feature_range=(0,1))

scaled_data = scaler.fit_transform(close_prices)

sequence_length = 60

X = []
y = []

for i in range(sequence_length, len(scaled_data)):
    X.append(scaled_data[i-sequence_length:i])
    y.append(scaled_data[i])

X = np.array(X)
y = np.array(y)

split_index = int(len(X)*0.8)

X_test = X[split_index:]
y_test = y[split_index:]

# -------------------------------------------------------
# PREDICTION
# -------------------------------------------------------

predictions = model.predict(X_test, verbose=0)

predictions = scaler.inverse_transform(predictions)

actual_prices = scaler.inverse_transform(y_test)

# -------------------------------------------------------
# MODEL EVALUATION
# -------------------------------------------------------

mae = mean_absolute_error(actual_prices, predictions)

mse = mean_squared_error(actual_prices, predictions)

rmse = math.sqrt(mse)

r2 = r2_score(actual_prices, predictions)

# -------------------------------------------------------
# SHOW METRICS
# -------------------------------------------------------

st.header("Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("MAE", f"{mae:.2f}")

col2.metric("RMSE", f"{rmse:.2f}")

col3.metric("R² Score", f"{r2:.4f}")

col4.metric("Test Samples", len(actual_prices))

# -------------------------------------------------------
# ACTUAL VS PREDICTED
# -------------------------------------------------------

st.header("Actual vs Predicted Stock Price")

fig2, ax2 = plt.subplots(figsize=(14,6))

ax2.plot(actual_prices,
         label="Actual Price",
         linewidth=2)

ax2.plot(predictions,
         label="Predicted Price",
         linewidth=2)

ax2.set_xlabel("Days")

ax2.set_ylabel("Stock Price")

ax2.set_title("Actual vs Predicted")

ax2.legend()

ax2.grid(True)

st.pyplot(fig2)

# -------------------------------------------------------
# NEXT DAY PREDICTION
# -------------------------------------------------------

last_60 = scaled_data[-60:]

last_60 = np.reshape(last_60, (1,60,1))

next_prediction = model.predict(last_60, verbose=0)

next_prediction = scaler.inverse_transform(next_prediction)

st.header("Next Day Prediction")

st.success(
    f"Predicted Next Closing Price: ${next_prediction[0][0]:.2f}"
)

# -------------------------------------------------------
# DOWNLOAD RESULTS
# -------------------------------------------------------

results = pd.DataFrame({

    "Actual Price": actual_prices.flatten(),

    "Predicted Price": predictions.flatten()

})

st.download_button(

    label="📥 Download Prediction Results",

    data=results.to_csv(index=False),

    file_name="prediction_results.csv",

    mime="text/csv"

)

# -------------------------------------------------------
# FOOTER
# -------------------------------------------------------

st.markdown("---")

st.caption(
    "Developed using TensorFlow, Keras, Streamlit, NumPy, Pandas and Scikit-Learn."
)