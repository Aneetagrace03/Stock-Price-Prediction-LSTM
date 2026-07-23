import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from tensorflow.keras.models import load_model

# ==========================================
# STEP 1: Load Dataset
# ==========================================

df = pd.read_csv("data/apple_stock.csv")

close_prices = df[["Close"]]

# ==========================================
# STEP 2: Scale Data
# ==========================================

scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(close_prices)

# ==========================================
# STEP 3: Create 60-Day Sequences
# ==========================================

sequence_length = 60

X = []
y = []

for i in range(sequence_length, len(scaled_data)):
    X.append(scaled_data[i-sequence_length:i])
    y.append(scaled_data[i])

X = np.array(X)
y = np.array(y)

# ==========================================
# STEP 4: Split Data
# ==========================================

split_index = int(len(X) * 0.8)

X_test = X[split_index:]
y_test = y[split_index:]

# ==========================================
# STEP 5: Load Trained Model
# ==========================================

model = load_model("models/lstm_model.keras")

print("Model loaded successfully!")

# ==========================================
# STEP 6: Make Predictions
# ==========================================

predictions = model.predict(X_test)

print("Prediction completed!")

# ==========================================
# STEP 7: Convert Back to Original Prices
# ==========================================

predictions = scaler.inverse_transform(predictions)

actual_prices = scaler.inverse_transform(y_test)

# ==========================================
# STEP 8: Model Evaluation
# ==========================================

mae = mean_absolute_error(actual_prices, predictions)
mse = mean_squared_error(actual_prices, predictions)
rmse = math.sqrt(mse)
r2 = r2_score(actual_prices, predictions)

print("\n========== MODEL EVALUATION ==========")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R² Score: {r2:.4f}")

# ==========================================
# STEP 9: Save Prediction Graph
# ==========================================

os.makedirs("images", exist_ok=True)

plt.figure(figsize=(15, 6))

plt.plot(actual_prices,
         color="blue",
         label="Actual Price",
         linewidth=2)

plt.plot(predictions,
         color="red",
         label="Predicted Price",
         linewidth=2)

plt.title("Apple Stock Price Prediction using LSTM", fontsize=16)

plt.xlabel("Time", fontsize=12)

plt.ylabel("Stock Price (USD)", fontsize=12)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig("images/actual_vs_predicted.png", dpi=300)

print("\nPrediction graph saved!")

print("Location: images/actual_vs_predicted.png")

plt.show()