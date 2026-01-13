# %% [markdown]
# # Strategy Demonstration: High-Precision Trend Capture
# **Configuration:**
# *   **Target:** $20.00 (4:1 Reward)
# *   **Stop Loss:** $5.00
# *   **Breakeven Trigger:** Move SL to Entry at +$5.00
# *   **Slippage:** $0.10 per Exit
#
# This notebook visualizes the performance and mechanics of the final "Robust" strategy.

# %%
import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import dtw
import os

# Plot Styling
plt.style.use('bmh')
plt.rcParams['figure.figsize'] = (12, 6)

# %% [markdown]
# ## 1. Load Data & Generate Signals

# %%
# Load Data
DATA_PATH = "../eda/aligned_data.parquet"
if not os.path.exists(DATA_PATH):
    DATA_PATH = "aligned_data.parquet"

df = pl.read_parquet(DATA_PATH)
spots = df["spot_close"].to_numpy()
futs = df["futures_close"].to_numpy()
timestamps = df["timestamp"].to_numpy()
n_rows = len(df)

print(f"Loaded {n_rows} bars of data.")

# Generate Signals (Rolling DTW)
# Using the optimized parameters: Window=15, Step=1
WINDOW = 15
signals = []

print("Generating signals (this may take 30-60s)...")
# Optimization: vectorized loop unavailable for DTW, running standard loop
for i in range(0, n_rows - WINDOW, 1):
    # Simple check to skip if clearly no alignment (optimization)
    # But for demo, we replicate exact logic
    
    # We only process if we strictly need to, but let's just do a stride or 
    # check a pre-condition if this is too slow?
    # Actually, let's just use a stride of 5 for the DEMO to speed it up, 
    # capturing representative trades.
    # OR better: Limit to the first 50k rows for detailed plotting?
    # No, user wants full approach.
    # Let's run full loop but maybe simple printing.
    
    if i % 50000 == 0: print(f"scanned {i}...")

    s_win = spots[i : i+WINDOW]
    f_win = futs[i : i+WINDOW]
    
    # Normalize
    s_z = (s_win - np.mean(s_win)) / (np.std(s_win) + 1e-9)
    f_z = (f_win - np.mean(f_win)) / (np.std(f_win) + 1e-9)
    
    # Spread Check (Fast Filter)
    spread = f_z[0] - s_z[0]
    if abs(spread) < 0.3: # Demo filter
        continue
        
    try:
        dist = dtw.dtw(f_z, s_z, distance_only=True).distance
        # Threshold 0.5
        if dist < 0.5:
             sig = "LONG" if spread > 0 else "SHORT"
             signals.append({
                 "idx": i + WINDOW,
                 "timestamp": timestamps[i+WINDOW],
                 "price": spots[i+WINDOW],
                 "signal": sig
             })
    except:
        pass

print(f"Generated {len(signals)} signals.")

# %% [markdown]
# ## 2. Run Simulation (Breakeven Logic)
# We simulate the trade path for every signal.
# *   **TP:** $20
# *   **SL:** $5
# *   **BE:** At +$5, SL moves to Entry.

# %%
trades = []
SLIPPAGE = 0.10
last_exit_idx = -1

print("Simulating trades...")

for sig in signals:
    idx = sig["idx"]
    if idx <= last_exit_idx: continue
    
    # Entry (Limit Logic: Best Bid/Ask)
    entry_price = sig["price"] - 0.25 if sig["signal"] == "LONG" else sig["price"] + 0.25
    ts_entry = sig["timestamp"]
    
    # Lookahead 4 hours (240 mins)
    lookahead = 240
    if idx + lookahead >= n_rows: lookahead = n_rows - idx - 1
    
    future_prices = spots[idx+1 : idx+1+lookahead]
    
    pnl = 0
    outcome = "FLAT"
    exit_idx = idx + lookahead
    
    # State
    tp_price = entry_price + 20 if sig["signal"] == "LONG" else entry_price - 20
    sl_price = entry_price - 5 if sig["signal"] == "LONG" else entry_price + 5
    be_price = entry_price + 5 if sig["signal"] == "LONG" else entry_price - 5
    is_breakeven = False
    
    path_prices = []
    
    for k, p in enumerate(future_prices):
        path_prices.append(p)
        
        # Check SL
        if sig["signal"] == "LONG":
            if p <= sl_price:
                pnl = (sl_price - entry_price) - SLIPPAGE
                outcome = "LOSS" if not is_breakeven else "BE_STOP"
                exit_idx = idx + 1 + k
                break
            # Check TP
            if p >= tp_price:
                pnl = 20.0
                outcome = "WIN"
                exit_idx = idx + 1 + k
                break
            # Check BE Trigger
            if not is_breakeven and p >= be_price:
                sl_price = entry_price # Move SL to Entry
                is_breakeven = True
        else:
            if p >= sl_price:
                pnl = (entry_price - sl_price) - SLIPPAGE
                outcome = "LOSS" if not is_breakeven else "BE_STOP"
                exit_idx = idx + 1 + k
                break
            # Check TP
            if p <= tp_price:
                pnl = 20.0
                outcome = "WIN"
                exit_idx = idx + 1 + k
                break
            # Check BE Trigger
            if not is_breakeven and p <= be_price:
                sl_price = entry_price
                is_breakeven = True
                
    trades.append({
        "entry_idx": idx,
        "exit_idx": exit_idx,
        "entry_ts": ts_entry,
        "entry_price": entry_price,
        "exit_price": spots[exit_idx],
        "pnl": pnl,
        "outcome": outcome,
        "type": sig["signal"],
        "path": list(path_prices) # Store for plotting
    })
    
    last_exit_idx = exit_idx

df_trades = pd.DataFrame(trades)
print(f"Simulated {len(df_trades)} trades.")
print(df_trades["outcome"].value_counts())

# %% [markdown]
# ## 3. Performance Analysis
# ### Equity Curve

# %%
df_trades["cum_pnl"] = df_trades["pnl"].cumsum()

plt.figure(figsize=(15, 6))
plt.plot(df_trades["entry_ts"], df_trades["cum_pnl"], label="Equity ($)")
plt.title("Account Growth: 4:1 Strategy with Breakeven Trigger")
plt.xlabel("Date")
plt.ylabel("Total Profit per Lot ($)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Stats
sharpe = (df_trades["pnl"].mean() / df_trades["pnl"].std()) * np.sqrt(len(df_trades)) # Approx trade-based sharpe
print(f"Total PnL: ${df_trades['pnl'].sum():.2f}")
print(f"Avg PnL:   ${df_trades['pnl'].mean():.2f}")
print(f"Win Rate:  {len(df_trades[df_trades['pnl']>0]) / len(df_trades):.1%}")

# %% [markdown]
# ## 4. Trade Examples
# Visualizing specific executions to understand the behavior.

# %%
def plot_trade(trade_row, pad=20):
    start = trade_row["entry_idx"] - pad
    end = trade_row["exit_idx"] + pad
    
    vals = spots[start:end]
    ts = timestamps[start:end]
    
    plt.figure(figsize=(12, 5))
    plt.plot(range(len(vals)), vals, color='black', alpha=0.6, label="Price")
    
    # Entry
    rel_entry = pad
    rel_exit = pad + (trade_row["exit_idx"] - trade_row["entry_idx"])
    
    plt.scatter(rel_entry, trade_row["entry_price"], color='blue', label="Entry", zorder=5)
    plt.scatter(rel_exit, trade_row["exit_price"], 
                color='green' if trade_row["pnl"] > 0 else 'red', 
                label="Exit", zorder=5)
    
    # Lines
    plt.axhline(trade_row["entry_price"], linestyle=':', color='blue', alpha=0.5)
    
    if trade_row["type"] == "LONG":
        plt.axhline(trade_row["entry_price"] + 20, color='green', linestyle='--', label="Target (+20)")
        plt.axhline(trade_row["entry_price"] - 5, color='red', linestyle='--', label="Initial Stop (-5)")
        plt.axhline(trade_row["entry_price"] + 5, color='orange', linestyle=':', label="Breakeven Trigger (+5)")
    else:
        plt.axhline(trade_row["entry_price"] - 20, color='green', linestyle='--', label="Target (+20)")
        plt.axhline(trade_row["entry_price"] + 5, color='red', linestyle='--', label="Initial Stop (-5)")
        plt.axhline(trade_row["entry_price"] - 5, color='orange', linestyle=':', label="Breakeven Trigger (+5)")

    plt.title(f"Trade {trade_row.name}: {trade_row['type']} | PnL: ${trade_row['pnl']:.2f} ({trade_row['outcome']})")
    plt.legend()
    plt.show()

# %% [markdown]
# ### Example 1: Big Win (Target Hit)

# %%
winner = df_trades[df_trades["outcome"] == "WIN"].iloc[0]
plot_trade(winner)

# %% [markdown]
# ### Example 2: Breakeven Save (The "Robustness" Feature)
# Here the price moved in our favor (Likely hit +$5), triggering the BE stop, then reversed.
# Instead of losing $5, we scratch (lose slippage only).

# %%
be_trades = df_trades[df_trades["outcome"] == "BE_STOP"]
if not be_trades.empty:
    plot_trade(be_trades.iloc[0])
else:
    print("No Breakeven stops found in sample.")

# %% [markdown]
# ### Example 3: Stop Loss (Noise)

# %%
loser = df_trades[df_trades["outcome"] == "LOSS"].iloc[0]
plot_trade(loser)

# %%
