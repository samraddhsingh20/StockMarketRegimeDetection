import yfinance as yf
import pandas as pd
import numpy as np

class DataProcessor:
    def __init__(self, config):
        self.ticker = config['data']['ticker']
        self.start = config['data']['start_date']
        self.end = config['data']['end_date']
        self.vol_window = config['features']['volatility_window']
        self.split_date = config['data']['train_test_split']

    def fetch_and_engineer(self):
        df = yf.download(self.ticker, start=self.start, end=self.end)
        if df.empty:
            raise ValueError(f"No data fetched for {self.ticker}")
        
        # 1. Log Returns (Stationary)
        df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))
        
        # 2. Realized Volatility
        df['volatility'] = df['log_return'].rolling(window=self.vol_window).std() * np.sqrt(252)
        
        df = df.dropna()
        
        # Strict Out-of-Sample Split
        train_df = df[:self.split_date].copy()
        test_df = df[self.split_date:].copy()
        
        return train_df, test_df