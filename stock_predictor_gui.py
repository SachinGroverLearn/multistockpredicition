import tkinter as tk
from tkinter import messagebox, filedialog
import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

def fetch_and_predict():
    stock_symbols = stock_entry.get().split(',')
    stock_symbols = [s.strip().upper() for s in stock_symbols]
    future_days = 30
    all_predictions = []

    for stock_symbol in stock_symbols:
        try:
            # Fetch historical data
            df = yf.download(stock_symbol, period='6mo')
            if df.empty:
                raise ValueError("No data found")

            df = df[['Close']].dropna()
            df['Days'] = np.arange(len(df))

            # Train the model
            X = df[['Days']]
            y = df['Close']
            model = LinearRegression()
            model.fit(X, y)

            # Forecast
            future_X = np.arange(len(df), len(df) + future_days).reshape(-1, 1)
            predictions = model.predict(future_X)
            future_dates = [df.index[-1] + timedelta(days=i+1) for i in range(future_days)]

            # Store for Excel
            temp_df = pd.DataFrame({
                "Stock": [stock_symbol] * future_days,
                "Date": future_dates,
                "Predicted_Close": predictions.flatten().round(2)
            })
            all_predictions.append(temp_df)

            # Plot the prediction
            plt.figure(figsize=(8, 4))
            plt.plot(df.index, df['Close'], label='Historical')
            plt.plot(future_dates, predictions, label='Forecast')
            plt.title(f"30-Day Forecast for {stock_symbol}")
            plt.xlabel("Date")
            plt.ylabel("Price")
            plt.xticks(rotation=45)
            plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            plt.legend()
            plt.tight_layout()
            plt.show()

            # Display in GUI
            result_text.insert(tk.END, f"\nPredicted Prices for {stock_symbol}:\n")
            for date, price in zip(future_dates, predictions.flatten()):
                result_text.insert(tk.END, f"{date.strftime('%Y-%m-%d')}: ₹{price:.2f}\n")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to process {stock_symbol}:\n{str(e)}")

    # Save to Excel
    if all_predictions:
        save_path = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel files", "*.xlsx")])
        if save_path:
            combined_df = pd.concat(all_predictions, ignore_index=True)
            combined_df.to_excel(save_path, index=False)
            messagebox.showinfo("Success", f"Predictions saved to:\n{save_path}")

# GUI
root = tk.Tk()
root.title("Stock Price Predictor (Multi-Stock)")

tk.Label(root, text="Enter Stock Symbols (comma-separated):").pack(pady=5)
stock_entry = tk.Entry(root, width=50)
stock_entry.pack()

tk.Button(root, text="Predict Prices", command=fetch_and_predict).pack(pady=10)

result_text = tk.Text(root, height=20, width=80)
result_text.pack()

root.mainloop()
