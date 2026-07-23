import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/apple_stock.csv")

# Convert Date column to datetime
df["Date"] = pd.to_datetime(df["Date"])

# Display information
print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# Closing Price Graph
plt.figure(figsize=(15,6))
plt.plot(df["Date"], df["Close"], color="blue")
plt.title("Apple Closing Price")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.grid(True)
plt.show()