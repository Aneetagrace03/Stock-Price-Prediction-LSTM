import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# ==========================================================
# STEP 1 : Load Dataset
# ==========================================================

print("=" * 60)
print("Loading Dataset...")
print("=" * 60)

df = pd.read_csv("data/apple_stock.csv")

close_prices = df[["Close"]]

print("Dataset Loaded Successfully")
print("Total Records:", len(df))

# ==========================================================
# STEP 2 : Scale Data
# ==========================================================

print("\nScaling Data...")

scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(close_prices)

print("Scaling Completed")

# ==========================================================
# STEP 3 : Create Sequences
# ==========================================================

print("\nCreating Training Sequences...")

sequence_length = 60

X = []
y = []

for i in range(sequence_length, len(scaled_data)):
    X.append(scaled_data[i-sequence_length:i])
    y.append(scaled_data[i])

X = np.array(X)
y = np.array(y)

print("Sequences Created Successfully")
print("X Shape :", X.shape)
print("y Shape :", y.shape)

# ==========================================================
# STEP 4 : Train-Test Split
# ==========================================================

split_index = int(len(X) * 0.80)

X_train = X[:split_index]
X_test = X[split_index:]

y_train = y[:split_index]
y_test = y[split_index:]

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ==========================================================
# STEP 5 : Build LSTM Model
# ==========================================================

print("\nBuilding LSTM Model...")

model = Sequential()

model.add(Input(shape=(X_train.shape[1], 1)))

model.add(
    LSTM(
        units=64,
        return_sequences=True
    )
)

model.add(Dropout(0.2))

model.add(
    LSTM(
        units=64,
        return_sequences=False
    )
)

model.add(Dropout(0.2))

model.add(Dense(32))

model.add(Dense(1))

print("\nModel Summary")

model.summary()

# ==========================================================
# STEP 6 : Compile Model
# ==========================================================

model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)

print("\nModel Compiled Successfully")

# ==========================================================
# STEP 7 : Callbacks
# ==========================================================

os.makedirs("models", exist_ok=True)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "models/best_lstm_model.keras",
    monitor="val_loss",
    save_best_only=True
)

# ==========================================================
# STEP 8 : Train Model
# ==========================================================

print("\nTraining Started...\n")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=30,
    batch_size=32,
    callbacks=[early_stop, checkpoint],
    verbose=1
)

print("\nTraining Completed Successfully")

# ==========================================================
# STEP 9 : Save Final Model
# ==========================================================

model.save("models/lstm_model.keras")

print("\nFinal Model Saved")

# ==========================================================
# STEP 10 : Plot Loss Curve
# ==========================================================

os.makedirs("images", exist_ok=True)

plt.figure(figsize=(12, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss",
    linewidth=2
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss",
    linewidth=2
)

plt.title("Training vs Validation Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig("images/loss_curve.png", dpi=300)

plt.show()

print("Loss Curve Saved")

# ==========================================================
# STEP 11 : Final Report
# ==========================================================

print("\n" + "=" * 60)

print("TRAINING FINISHED SUCCESSFULLY")

print("=" * 60)

print("Model Location : models/lstm_model.keras")

print("Best Model     : models/best_lstm_model.keras")

print("Loss Graph     : images/loss_curve.png")

print("=" * 60)