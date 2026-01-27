
import numpy as np
import pandas as pd
import polars as pl
from typing import Dict, List, Optional, Tuple
import os

class IRSGenerator:
    """
    Index-Relative Strength (IRS) Signal Generator.
    Computes synthetic currency indices and identifies structural gaps for mean-reversion trading.
    """
    
    def __init__(self, z_window_days: float = 20.0, timeframe_hours: float = 4.0):
        self.z_window = int((z_window_days * 24) / timeframe_hours)
        self.tf_hours = timeframe_hours
        self.currencies = ['USD', 'EUR', 'GBP', 'JPY', 'AUD', 'CAD', 'CHF', 'NZD', 'XAU', 'XAG', 'XBR']
        self.pair_map = {
            'EURUSD': ('EUR', 'USD'),
            'GBPUSD': ('GBP', 'USD'),
            'USDJPY': ('USD', 'JPY'),
            'AUDUSD': ('AUD', 'USD'),
            'USDCAD': ('USD', 'CAD'),
            'USDCHF': ('USD', 'CHF'),
            'NZDUSD': ('NZD', 'USD'),
            'EURGBP': ('EUR', 'GBP'),
            'EURJPY': ('EUR', 'JPY'),
            'GBPJPY': ('GBP', 'JPY'),
            'EURAUD': ('EUR', 'AUD'),
            'EURCAD': ('EUR', 'CAD'),
            'AUDJPY': ('AUD', 'JPY'),
            'GBPCAD': ('GBP', 'CAD'),
            'XAUUSD': ('XAU', 'USD'),
            'XAGUSD': ('XAG', 'USD'),
            'XBRUSD': ('XBR', 'USD')
        }
        
    def compute_indices(self, prices_df: pd.DataFrame) -> pd.DataFrame:
        """
        Given a DataFrame indexed by timestamp with currency pairs as columns,
        computes synthetic geometric indices for all major currencies.
        """
        # 1. Normalize all to USD units
        units = pd.DataFrame(index=prices_df.index)
        units['USD'] = 1.0
        
        # Populate direct and indirect USD links
        if 'EURUSD' in prices_df.columns: units['EUR'] = prices_df['EURUSD']
        if 'GBPUSD' in prices_df.columns: units['GBP'] = prices_df['GBPUSD']
        if 'USDJPY' in prices_df.columns: units['JPY'] = 1.0 / prices_df['USDJPY']
        if 'AUDUSD' in prices_df.columns: units['AUD'] = prices_df['AUDUSD']
        if 'USDCAD' in prices_df.columns: units['CAD'] = 1.0 / prices_df['USDCAD']
        if 'USDCHF' in prices_df.columns: units['CHF'] = 1.0 / prices_df['USDCHF']
        if 'NZDUSD' in prices_df.columns: units['NZD'] = prices_df['NZDUSD']
        if 'XAUUSD' in prices_df.columns: units['XAU'] = prices_df['XAUUSD']
        if 'XAGUSD' in prices_df.columns: units['XAG'] = prices_df['XAGUSD']
        if 'XBRUSD' in prices_df.columns: units['XBR'] = prices_df['XBRUSD']
        
        # Ensure we only use currencies that have data
        active_curs = [c for c in self.currencies if c in units.columns]
        
        # 2. Geometric Mean Indices
        # Index(C) = exp(mean(ln(C/Other_i))) for all Other_i in basket
        # Robust Logic (Phase 100): Use nanmean to handle missing components (e.g. Silver/Oil)
        indices = pd.DataFrame(index=prices_df.index)
        
        for c1 in active_curs:
            log_cross_rates = []
            for c2 in active_curs:
                if c1 == c2: continue
                # Value of c1 in units of c2
                rate = units[c1] / units[c2]
                log_cross_rates.append(np.log(rate))
            
            # Use nanmean to avoid entire row failure if one component (Silver) is missing
            # Convert list of Series to 2D array
            rates_matrix = np.array([r.values for r in log_cross_rates])
            mean_log = np.nanmean(rates_matrix, axis=0) # Axis 0 is component axis in this stacked array
            indices[f"{c1}_INDEX"] = np.exp(mean_log)
            
        return indices

    def generate_signals(self, prices_df: pd.DataFrame, threshold: float = 2.0) -> pd.DataFrame:
        """
        Generates Z-Score divergence signals for a set of target pairs.
        Returns a DataFrame of Z-scores.
        """
        indices = self.compute_indices(prices_df)
        signals = pd.DataFrame(index=prices_df.index)
        
        # Determine targets dynamically (Any pair we can map)
        potential_targets = [p for p in prices_df.columns if p in self.pair_map]
        
        for pair in potential_targets:
            base, quote = self.pair_map[pair]
            
            # Skip if we couldn't build indices for base or quote
            if f"{base}_INDEX" not in indices or f"{quote}_INDEX" not in indices:
                continue
                
            market_price = prices_df[pair]
            theory_price = indices[f"{base}_INDEX"] / indices[f"{quote}_INDEX"]
            
            # Gap = ln(Market) - ln(Theory)
            gap = np.log(market_price) - np.log(theory_price)
            
            # De-mean with long-term rolling window to handle structural drift
            # (In production, we would use pre-computed means or very long windows)
            rolling_mean = gap.rolling(window=self.z_window).mean()
            rolling_std = gap.rolling(window=self.z_window).std()
            
            z_score = (gap - rolling_mean) / rolling_std
            signals[f"{pair}_Z"] = z_score
            
            # Binary Signal
            signals[f"{pair}_SIGNAL"] = 0
            signals.loc[z_score > threshold, f"{pair}_SIGNAL"] = -1 # Sell (Overvalued)
            signals.loc[z_score < -threshold, f"{pair}_SIGNAL"] = 1 # Buy (Undervalued)

        return signals

if __name__ == "__main__":
    # Self-test using historical data
    from src.forge.train import TitanTrainer
    
    print("Self-Testing IRSGenerator...")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    df_pivoted = df.select(["timestamp", "pair", "close"])
    df_4h = df_pivoted.group_by_dynamic("timestamp", every="4h", group_by="pair").agg(pl.col("close").last())
    pdf = df_4h.pivot(index="timestamp", on="pair", values="close").to_pandas()
    pdf = pdf.set_index("timestamp").sort_index().ffill().dropna()
    
    gen = IRSGenerator()
    sigs = gen.generate_signals(pdf)
    
    print("\nProduction Signal Sample (EURGBP):")
    print(sigs[['EURGBP_Z', 'EURGBP_SIGNAL']].tail(10))
    
    # Verify non-zero signals
    sig_count = (sigs['EURGBP_SIGNAL'] != 0).sum()
    print(f"\nTotal EURGBP Signals Generated: {sig_count}")
    
    if sig_count > 0:
        print("IRSGenerator: SUCCESS (Signals generated)")
    else:
        print("IRSGenerator: FAILED (No signals)")
