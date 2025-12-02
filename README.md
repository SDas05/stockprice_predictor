# Tesla Stock Price Predictor

A comprehensive machine learning project that predicts Tesla (TSLA) stock prices using both traditional time series analysis (ARIMA) and deep learning (LSTM) approaches.

## 🚀 Features

- **ARIMA Model**: Traditional time series forecasting for Tesla stock prices
- **LSTM Neural Network**: Deep learning approach for price prediction
- **Data Visualization**: Comprehensive plots for data analysis and model evaluation
- **Long-term Forecasting**: Predictions extending to the end of 2027
- **Model Evaluation**: Residual analysis and performance metrics

## 📊 Project Structure

The project is divided into three main parts:

### Part 1: Data Collection & ARIMA Forecasting
- Fetches Tesla stock data from 2016-06-14 to present using `yfinance`
- Implements ARIMA(5,1,0) model for time series forecasting
- Scales data using MinMaxScaler
- Generates forecasts until December 31, 2027

### Part 2: LSTM Model Training
- Creates sequences for time series prediction
- Implements LSTM neural network with dropout regularization
- Trains the model with customizable hyperparameters
- Saves the best model for future use

### Part 3: Model Evaluation
- Evaluates LSTM model performance on test data
- Compares actual vs predicted prices
- Analyzes residuals for model assessment
- Provides comprehensive visualization

## 🛠️ Requirements

```python
pandas
yfinance
matplotlib
scikit-learn
numpy
statsmodels
torch
```

## 📦 Installation

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/tesla-stock-predictor.git
cd tesla-stock-predictor
```

2. Install required packages:
```bash
pip install pandas yfinance matplotlib scikit-learn numpy statsmodels torch
```

## 🚀 Usage

Run the main script:
```bash
python stockprice_predictor.py
```

The script will:
1. Download Tesla stock data
2. Train ARIMA and LSTM models
3. Generate predictions
4. Display visualization plots
5. Save the trained LSTM model as `best_lstm_model.pth`

## 📈 Model Architecture

### ARIMA Model
- **Order**: (5, 1, 0)
- **Purpose**: Traditional time series forecasting
- **Output**: Daily price forecasts until end of 2027

### LSTM Model
- **Input Size**: 1 (closing price)
- **Hidden Size**: 50 neurons
- **Sequence Length**: 60 days
- **Dropout**: 0.2
- **Optimizer**: Adam (lr=0.001)
- **Loss Function**: Mean Squared Error (MSE)

## 📊 Hyperparameters

```python
learning_rate = 0.001
batch_size = 65
num_epochs = 50
hidden_size = 50
sequence_length = 60
```

## 🎯 Results

The model provides:
- Training loss visualization over epochs
- Actual vs predicted price comparisons
- Residual analysis for model evaluation
- Long-term price forecasts

## 📁 Files Generated

- `best_lstm_model.pth`: Saved LSTM model state dictionary
- Various matplotlib plots showing:
  - Original vs scaled stock prices
  - Training loss over epochs
  - Actual vs predicted prices
  - Residual analysis

## ⚠️ Disclaimer

This project is for educational and research purposes only. Stock price predictions are inherently uncertain and should not be used as the sole basis for investment decisions. Always consult with financial professionals before making investment choices.

## 🤝 Contributing

Feel free to fork this project and submit pull requests for improvements. Some areas for enhancement:
- Additional technical indicators
- More sophisticated model architectures
- Cross-validation techniques
- Multiple stock symbols support
- Real-time prediction capabilities


## 📧 Contact

For questions or suggestions, please open an issue on GitHub.

---

**Happy Trading! 📈**
