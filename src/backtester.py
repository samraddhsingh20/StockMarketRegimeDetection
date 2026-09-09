import numpy as np
import pandas as pd

class Backtester:
    def __init__(self):
        # State 0: Low Vol (Long), State 1: High Vol (Cash)
        self.regime_weights = {0: 1.0, 1: 0.0}

    def run(self, df, regime_col='regime', tc_bps=5):
        # Shift regimes by 1 day to prevent LOOK-AHEAD BIAS. 
        df['position'] = df[regime_col].shift(1).map(self.regime_weights)
        
        # Calculate when a trade actually occurs (position changes)
        df['trade'] = df['position'].diff().fillna(0).abs()
        
        # Transaction costs (e.g., 5 basis points per trade)
        transaction_costs = df['trade'] * (tc_bps / 10000)
        
        # Net Strategy Return = Gross Return - Transaction Costs
        df['strategy_return'] = (df['position'] * df['log_return']) - transaction_costs
        df['buy_and_hold'] = df['log_return']
        
        df = df.dropna()
        
        # Calculate cumulative returns
        df['cum_strategy'] = np.exp(df['strategy_return'].cumsum())
        df['cum_bnh'] = np.exp(df['buy_and_hold'].cumsum())
        
        return df

    def calculate_metrics(self, df):
        # Annualized Sharpe Ratio
        strat_sharpe = (df['strategy_return'].mean() / df['strategy_return'].std()) * np.sqrt(252)
        bnh_sharpe = (df['buy_and_hold'].mean() / df['buy_and_hold'].std()) * np.sqrt(252)
        
        return {"Strategy_Sharpe": strat_sharpe, "BnH_Sharpe": bnh_sharpe}
        