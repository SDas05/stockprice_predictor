# -*- coding: utf-8 -*-

import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import statsmodels.api as sm
from datetime import datetime, timedelta

# Fetching the Tesla stock data
ticker = yf.Ticker("TSLA")
start_date = "2016-06-14"
df = ticker.history(start=start_date, end=None)
df = df[['Close']]
df.reset_index(inplace=True)

# Scaling the 'Close' prices
scaler = MinMaxScaler(feature_range=(0, 1))
df['Scaled_Close'] = scaler.fit_transform(df[['Close']])

# Fit the ARIMA model
model = sm.tsa.ARIMA(df['Close'], order=(5, 1, 0))  # (p,d,q) order for ARIMA
model_fit = model.fit()

# Forecasting
last_date = df['Date'].iloc[-1].to_pydatetime()  # Convert Timestamp to datetime
forecast_periods = (datetime(2027, 12, 31) - last_date).days  # days till end of 2027
forecast = model_fit.forecast(steps=forecast_periods)[0]

# Creating future dates
future_dates = [last_date + timedelta(days=i) for i in range(1, forecast_periods+1)]

# Preparing the forecast DataFrame
forecast_df = pd.DataFrame({'Date': future_dates, 'Close': forecast})
df = pd.concat([df, forecast_df])

# Scaling the forecasted 'Close' prices
df['Scaled_Close'] = scaler.fit_transform(df[['Close']])

# Plotting data
plt.figure(figsize=(12, 6))
plt.plot(df['Date'], df['Close'], label='Original Close Prices')
plt.plot(df['Date'], df['Scaled_Close'], label='Scaled Close Prices')
plt.title('Tesla Stock Prices with Forecast')
plt.xlabel('Date')
plt.ylabel('Close Price')
plt.legend()
plt.show()

# Print first few rows of the DataFrame to verify the structure
print(df.head())
print(df.tail())

"""# Part 2"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.model_selection import train_test_split

# Hyperparameters
learning_rate = 0.001
batch_size = 65
num_epochs = 50
hidden_size = 50
sequence_length = 60

def create_sequences(data, seq_length):
    """
    Create sequences of length 'seq_length' from the given data.
    """
    sequences = []
    for i in range(len(data) - seq_length):
        seq = data[i:i + seq_length]
        label = data[i + seq_length]
        sequences.append((seq, label))
    return sequences

#Load the scaled data from Part 1
scaled_data = df['Scaled_Close'].values
train_data, test_data = train_test_split(scaled_data, test_size=0.2, shuffle=False)

#Training and Testing Sequence
train_sequences = create_sequences(train_data, sequence_length)
test_sequences = create_sequences(test_data, sequence_length)

#Convert sequences to PyTorch tensors
def prepare_dataloader(sequences, batch_size):
    inputs = torch.tensor([seq[0] for seq in sequences], dtype=torch.float32)
    targets = torch.tensor([seq[1] for seq in sequences], dtype=torch.float32)
    dataset = torch.utils.data.TensorDataset(inputs, targets)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

train_loader = prepare_dataloader(train_sequences, batch_size)
test_loader = prepare_dataloader(test_sequences, batch_size)

#LSTM Model
class StockPriceLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(StockPriceLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        hn = self.dropout(hn[-1])
        out = self.fc(hn)
        return out

#Model initialization
input_size = 1
output_size = 1
model = StockPriceLSTM(input_size, hidden_size, output_size)

#Loss and optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

#Train the Model
def train_model(model, train_loader, criterion, optimizer, num_epochs):
    train_loss_history = []
    model.train()
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for batch in train_loader:
            inputs, targets = batch
            inputs = inputs.unsqueeze(-1)
            targets = targets.unsqueeze(-1)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        train_loss_history.append(avg_loss)
        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {avg_loss:.4f}")

    return train_loss_history

train_loss_history = train_model(model, train_loader, criterion, optimizer, num_epochs)

#Training Loss Data
plt.figure(figsize=(10, 6))
plt.plot(train_loss_history, label='Training Loss')
plt.title('Training Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()

#Best Model
torch.save(model.state_dict(), "best_lstm_model.pth")

"""## Part 3"""

import numpy as np

#Evaluate the Model
def evaluate_model(model, test_loader, criterion):
    model.eval()
    test_loss = 0.0
    predictions = []
    actuals = []

    with torch.no_grad():
        for batch in test_loader:
            inputs, targets = batch
            inputs = inputs.unsqueeze(-1)
            targets = targets.unsqueeze(-1)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            test_loss += loss.item()

            predictions.extend(outputs.squeeze().tolist())
            actuals.extend(targets.squeeze().tolist())

    avg_test_loss = test_loss / len(test_loader)
    print(f"Test Loss (MSE): {avg_test_loss:.4f}")
    return predictions, actuals, avg_test_loss

model = StockPriceLSTM(input_size, hidden_size, output_size)
model.load_state_dict(torch.load("best_lstm_model.pth"))

predictions, actuals, test_loss = evaluate_model(model, test_loader, criterion)

#Graphing Data
def plot_predictions(predictions, actuals):
    """
    Plot the model predictions against the actual stock prices.
    """
    plt.figure(figsize=(12, 6))
    plt.plot(actuals, label="Actual Prices", color='blue')
    plt.plot(predictions, label="Predicted Prices", color='green')
    plt.title("Actual vs Predicted Stock Prices")
    plt.xlabel("Time Steps")
    plt.ylabel("Scaled Close Price")
    plt.legend()
    plt.show()

plot_predictions(predictions, actuals)


residuals = np.array(actuals) - np.array(predictions)

#Plot residuals
plt.figure(figsize=(10, 5))
plt.plot(residuals, label="Residuals", color='orange')
plt.title("Residuals")
plt.xlabel("Time Steps")
plt.ylabel("Residual Value")
plt.legend()
plt.show()