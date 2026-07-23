import os
import yfinance as yf

# Create data folder
os.makedirs("data", exist_ok=True)

# Download Apple stock data
df = yf.download(
    "AAPL",
    start="2015-01-01",
    auto_adjust=False,
    progress=False
)

# Flatten columns if needed
if hasattr(df.columns, "levels"):
    df.columns = df.columns.get_level_values(0)

# Save CSV
df.to_csv("data/apple_stock.csv", index=True)

print("Download completed!")
print(df.head())