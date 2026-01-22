"""
Stock Price Predictor using LSTM
Author: Nachu | MSc AI/ML @ Dublin City University
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, List
import matplotlib.pyplot as plt


class StockDataset(Dataset):
    """PyTorch Dataset for stock sequences."""
    
    def __init__(self, data: np.ndarray, seq_length: int = 60):
        self.data = torch.FloatTensor(data)
        self.seq_length = seq_length
    
    def __len__(self):
        return len(self.data) - self.seq_length
    
    def __getitem__(self, idx):
        x = self.data[idx:idx + self.seq_length]
        y = self.data[idx + self.seq_length, 0]  # Predict close price
        return x, y


class LSTMPredictor(nn.Module):
    """LSTM model for stock price prediction."""
    
    def __init__(self, input_size: int = 5, hidden_size: int = 64, 
                 num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        return self.fc(last_output).squeeze()


class StockPredictor:
    """
    Complete stock prediction system.
    
    Features technical indicators and LSTM prediction.
    """
    
    def __init__(self, ticker: str, seq_length: int = 60):
        self.ticker = ticker
        self.seq_length = seq_length
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.scaler = MinMaxScaler()
        self.model = None
    
    def fetch_data(self, period: str = "2y") -> pd.DataFrame:
        """Fetch stock data from Yahoo Finance."""
        df = yf.download(self.ticker, period=period, progress=False)
        df = self._add_technical_indicators(df)
        return df.dropna()
    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators to dataframe."""
        # Moving averages
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        
        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = exp1 - exp2
        
        # Bollinger Bands
        df['BB_middle'] = df['Close'].rolling(window=20).mean()
        df['BB_std'] = df['Close'].rolling(window=20).std()
        
        return df
    
    def prepare_data(self, df: pd.DataFrame) -> Tuple[DataLoader, DataLoader]:
        """Prepare data for training."""
        # Select features
        features = ['Close', 'Volume', 'RSI', 'MACD', 'SMA_20']
        data = df[features].values
        
        # Scale data
        scaled_data = self.scaler.fit_transform(data)
        
        # Split into train/test
        train_size = int(len(scaled_data) * 0.8)
        train_data = scaled_data[:train_size]
        test_data = scaled_data[train_size - self.seq_length:]
        
        train_dataset = StockDataset(train_data, self.seq_length)
        test_dataset = StockDataset(test_data, self.seq_length)
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        return train_loader, test_loader
    
    def train(self, train_loader: DataLoader, epochs: int = 50, lr: float = 0.001):
        """Train the LSTM model."""
        self.model = LSTMPredictor(input_size=5).to(self.device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)
        
        history = {'loss': []}
        
        for epoch in range(epochs):
            self.model.train()
            total_loss = 0
            
            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device)
                
                optimizer.zero_grad()
                pred = self.model(x)
                loss = criterion(pred, y)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / len(train_loader)
            history['loss'].append(avg_loss)
            scheduler.step(avg_loss)
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}")
        
        return history
    
    def predict(self, df: pd.DataFrame, days: int = 30) -> np.ndarray:
        """Predict future prices."""
        if self.model is None:
            raise ValueError("Model not trained")
        
        self.model.eval()
        features = ['Close', 'Volume', 'RSI', 'MACD', 'SMA_20']
        last_sequence = df[features].tail(self.seq_length).values
        last_sequence = self.scaler.transform(last_sequence)
        
        predictions = []
        current_seq = torch.FloatTensor(last_sequence).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            for _ in range(days):
                pred = self.model(current_seq).cpu().numpy()
                predictions.append(pred[0])
                
                # Update sequence (simplified - just shift)
                new_row = current_seq[0, -1, :].cpu().numpy()
                new_row[0] = pred[0]
                current_seq = torch.cat([
                    current_seq[:, 1:, :],
                    torch.FloatTensor(new_row).unsqueeze(0).unsqueeze(0).to(self.device)
                ], dim=1)
        
        # Inverse transform predictions
        dummy = np.zeros((len(predictions), 5))
        dummy[:, 0] = predictions
        predictions_actual = self.scaler.inverse_transform(dummy)[:, 0]
        
        return predictions_actual
    
    def evaluate(self, test_loader: DataLoader) -> dict:
        """Evaluate model on test set."""
        self.model.eval()
        predictions, actuals = [], []
        
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(self.device)
                pred = self.model(x).cpu().numpy()
                predictions.extend(pred)
                actuals.extend(y.numpy())
        
        predictions = np.array(predictions)
        actuals = np.array(actuals)
        
        mse = np.mean((predictions - actuals) ** 2)
        mae = np.mean(np.abs(predictions - actuals))
        
        return {'MSE': mse, 'MAE': mae, 'RMSE': np.sqrt(mse)}


# Streamlit App
def create_app():
    import streamlit as st
    
    st.set_page_config(page_title="Stock Predictor", page_icon="📈")
    st.title("📈 Stock Price Predictor")
    
    ticker = st.text_input("Stock Ticker", value="AAPL")
    
    col1, col2 = st.columns(2)
    with col1:
        epochs = st.slider("Training Epochs", 10, 100, 30)
    with col2:
        forecast_days = st.slider("Forecast Days", 7, 60, 30)
    
    if st.button("🚀 Train & Predict"):
        with st.spinner("Training model..."):
            predictor = StockPredictor(ticker)
            df = predictor.fetch_data()
            
            st.subheader("📊 Historical Data")
            st.line_chart(df['Close'].tail(200))
            
            train_loader, test_loader = predictor.prepare_data(df)
            predictor.train(train_loader, epochs=epochs)
            
            metrics = predictor.evaluate(test_loader)
            st.subheader("📉 Model Metrics")
            col1, col2, col3 = st.columns(3)
            col1.metric("MSE", f"{metrics['MSE']:.6f}")
            col2.metric("MAE", f"{metrics['MAE']:.6f}")
            col3.metric("RMSE", f"{metrics['RMSE']:.6f}")
            
            predictions = predictor.predict(df, days=forecast_days)
            st.subheader(f"🔮 {forecast_days}-Day Forecast")
            st.line_chart(predictions)
            
            st.warning("⚠️ This is for educational purposes only. Not financial advice.")


if __name__ == "__main__":
    create_app()
