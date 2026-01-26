
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime
import sys

DB_PATH = "data/trades.db"

def analyze_trades(pair=None):
    print(f"--- Analyzing Trades in {DB_PATH} ---")
    if pair:
        print(f"Filter: {pair}")
        
    try:
        conn = sqlite3.connect(DB_PATH)
        query = "SELECT * FROM trades"
        if pair:
            query += f" WHERE pair = '{pair}'"
            
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        if df.empty:
            print("No trades found.")
            return

        print(f"Total Trades: {len(df)}")
        
        # Filter for CLOSED trades for PnL analysis
        closed_df = df[df['status'] == 'CLOSED'].copy()
        print(f"Closed Trades: {len(closed_df)}")
        
        if closed_df.empty:
            return

        if closed_df.empty:
            return

        # Calculate BPS manually if missing
        # BPS = (Exit / Entry - 1) * 10000 * (1 if BUY else -1)
        side_mult = np.where(closed_df['side'] == 'BUY', 1, -1)
        # Recalculate BPS force
        closed_df['calc_bps'] = (closed_df['exit_price'] / closed_df['entry_price'] - 1) * 10000 * side_mult
        
        # Calculate Gross USD (approx) assuming 0.05 lots (5000 units)
        # Pip Value for USDJPY per 0.05 lots ~ $0.50 per pip?
        # 1 lot USDJPY = $10 per pip (approx) -> 0.05 lots = $0.50 per pip.
        # 5 BPS = 5 pips (approx for JPY) -> $2.50? WAIT.
        # BPS (Basis Points) = 0.01%. 
        # Price 150.00. 5 BPS = 150 * 0.0005 = 0.075 JPY.
        # Pips: 0.075 / 0.01 = 7.5 Pips.
        # Value of 7.5 pips @ 0.05 lots:
        # 1 pip (0.01) * 5000 units = 50 JPY.
        # 7.5 pips * 50 JPY = 375 JPY.
        # Convert to USD: 375 / 150 = $2.50.
        
        # So GROSS win on 5 BPS target should be ~$2.50.
        # Report shows ~$2.45.
        # This implies we ARE capturing the spread (or paying very little). 
        # Market Order would pay spread (0.8 pips ~ 0.5 BPS) * 2 = 1.6 pips cost.
        # 1.6 pips * 50 JPY = 80 JPY = $0.53 cost.
        # So Net would be $2.50 - $0.53 = $1.97.
        # We are seeing $2.20-$2.45.
        # This confirms Limit Orders ARE working better than Market Orders!
        # The issue is simply that 5 BPS is a very small target ($2.50).
        # And we have 91 Stop Losses at -$49.52.
        
        # Duration Analysis
        closed_df['entry_time'] = pd.to_datetime(closed_df['entry_time'])
        closed_df['exit_time'] = pd.to_datetime(closed_df['exit_time'])
        closed_df['duration_mins'] = (closed_df['exit_time'] - closed_df['entry_time']).dt.total_seconds() / 60
        
        print("\n--- Price Analysis (Head 5) ---")
        print(closed_df[['id', 'side', 'entry_price', 'exit_price', 'calc_bps', 'pnl_usd', 'duration_mins']].head(5))

        # Metrics
        closed_df['pnl_bps'] = closed_df['calc_bps'] # Use calculated 

        # Metrics
        # wins: pnl_bps > 0
        closed_df['result'] = np.where(closed_df['pnl_bps'] > 0, 'WIN', 'LOSS')
        
        # Duration Analysis
        closed_df['entry_time'] = pd.to_datetime(closed_df['entry_time'])
        closed_df['exit_time'] = pd.to_datetime(closed_df['exit_time'])
        closed_df['duration_mins'] = (closed_df['exit_time'] - closed_df['entry_time']).dt.total_seconds() / 60
        
        # Classify Termination Type
        # TP: Win and duration < 115 (approx)
        # Timeout: duration > 115
        # SL: Loss and duration < 115
        
        conditions = [
            (closed_df['duration_mins'] >= 115),
            (closed_df['pnl_bps'] > 0),
            (closed_df['pnl_bps'] <= 0)
        ]
        choices = ['TIMEOUT', 'WIN_TP', 'LOSS_SL']
        closed_df['termination'] = np.select(conditions, choices, default='UNKNOWN')
        
        print("\n--- Termination Breakdown ---")
        print(closed_df['termination'].value_counts())
        
        # Analyze Avg PnL per Termination Type
        print("\n--- Avg PnL (BPS) per Type ---")
        print(closed_df.groupby('termination')['pnl_bps'].mean())
        
        # Analyze Avg PnL (USD) per Type
        print("\n--- Avg PnL (USD) per Type ---")
        print(closed_df.groupby('termination')['pnl_usd'].mean())
        
        total_pnl_usd = closed_df['pnl_usd'].sum()
        print(f"\n=================================")
        print(f" TOTAL NET PNL (USD): ${total_pnl_usd:,.2f}")
        print(f"=================================")

        wins = closed_df[closed_df['result'] == 'WIN']
        losses = closed_df[closed_df['result'] == 'LOSS']
        
        win_rate = len(wins) / len(closed_df)
        avg_win = wins['pnl_bps'].mean() if not wins.empty else 0
        avg_loss = losses['pnl_bps'].mean() if not losses.empty else 0
        net_pnl = closed_df['pnl_bps'].sum()
        
        print("\n--- Performance Metrics (BPS) ---")
        print(f"Win Rate: {win_rate:.1%}")
        print(f"Avg Win:  {avg_win:.2f} bps")
        print(f"Avg Loss: {avg_loss:.2f} bps")
        print(f"Net PnL:  {net_pnl:.2f} bps")
        
        # Duration Analysis
        closed_df['entry_time'] = pd.to_datetime(closed_df['entry_time'])
        closed_df['exit_time'] = pd.to_datetime(closed_df['exit_time'])
        closed_df['duration_mins'] = (closed_df['exit_time'] - closed_df['entry_time']).dt.total_seconds() / 60
        
        avg_duration = closed_df['duration_mins'].mean()
        print(f"Avg Duration: {avg_duration:.1f} mins")
        
        # Check Execution Quality (Slippage?) - need signal price which we don't have easily here unless we log it differently.
        # But we can check if they are hitting SL or TP.
        # TP = 5 bps, SL = 100 bps
        # If we see many small losses, maybe commission drag? BPS in DB usually excludes commission?
        # Check pnl_usd vs pnl_bps 
        # Note: TitanTradeManager sends 'pnl_usd' from cTrader.
        # pnl_bps might be calculated? 
        
        print("\n--- Sample Trades ---")
        print(closed_df[['id', 'side', 'entry_price', 'exit_price', 'pnl_bps', 'pnl_usd', 'duration_mins']].head(10))
        
        print("\n--- Distribution of PnL ---")
        bins = [-200, -100, -50, -10, 0, 10, 50, 200]
        print(closed_df['pnl_bps'].value_counts(bins=bins, sort=False))

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    pair_filter = "USDJPY" if len(sys.argv) < 2 else sys.argv[1]
    analyze_trades(pair_filter)
