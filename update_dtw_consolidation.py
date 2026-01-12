
import nbformat

NB_PATH = "eda/03_dtw_analysis.ipynb"

with open(NB_PATH, 'r') as f:
    nb = nbformat.read(f, as_version=4)

cells_to_add = [
    # Section 6: Execution Viability
    nbformat.v4.new_markdown_cell("# 6. Execution Viability (Execution Costs)\nWe analyze the stability of the Spot Bid-Ask spread during Regime B dislocations using high-frequency tick data."),
    nbformat.v4.new_code_cell("""
# 6.1 Load and Process Spot Tick Data
import glob
import os

# Define path to raw tick data (assuming available in data/xauusd/tick)
TICK_DIR = "data/xauusd/tick"
tick_files = glob.glob(os.path.join(TICK_DIR, "*.parquet"))
tick_files.sort()

if tick_files:
    print(f"Found {len(tick_files)} tick files.")
    
    # Process into 1-minute spread stats (Lazy Frame)
    q_spot = (
        pl.scan_parquet(tick_files)
        .sort("timestamp")
        .set_sorted("timestamp")
        .group_by_dynamic("timestamp", every="1m")
        .agg([
            pl.col("spread").mean().alias("spread_mean"),
            pl.col("spread").max().alias("spread_max"),
            pl.len().alias("tick_count")
        ])
    )
    
    df_spot = q_spot.collect()
    print("Computed Spot Spread Stats.")
else:
    print("Warning: No tick data found. Skipping execution analysis.")
    df_spot = None
"""),
    nbformat.v4.new_code_cell("""
# 6.2 Compare Execution Costs by Regime
if df_spot is not None:
    # Join with Regime data (calculated in Section 4/5)
    # We need to map our 'events' or 'is_regime_b' back to the main DataFrame
    # Assuming 'stats_df' or 'df' has 'is_regime_b'
    
    # Let's ensure 'df' has the 'is_regime_b' column from previous section
    # If not, we re-derive it
    if "is_regime_b" not in df.columns:
        # Re-apply mask from Section 4
        regime_mask = np.full(len(df), False)
        for ev in events: 
            for idx in ev:
                start = max(0, idx - WINDOW_SIZE // 2)
                end = min(len(df), idx + WINDOW_SIZE // 2)
                regime_mask[start:end] = True
        df = df.with_columns(pl.Series("is_regime_b", regime_mask))

    # Join
    df_exec = df.join(df_spot, on="timestamp", how="inner")
    
    # Aggregate
    exec_stats = df_exec.group_by("is_regime_b").agg([
        pl.col("spread_mean").mean().alias("Avg Spread ($)"),
        pl.col("spread_max").mean().alias("Avg Max Spread ($)"),
        pl.col("tick_count").mean().alias("Liquidity (Ticks/min)")
    ])
    
    print("--- Execution Cost Analysis ---")
    print(exec_stats)
    
    # Ratio
    spread_b = exec_stats.filter(pl.col("is_regime_b") == True)["Avg Spread ($)"].item()
    spread_a = exec_stats.filter(pl.col("is_regime_b") == False)["Avg Spread ($)"].item()
    print(f"Spread Multiplier (Dislocation / Normal): {spread_b / spread_a:.2f}x")
"""),

    # Section 7: Move Size & Seasonality
    nbformat.v4.new_markdown_cell("# 7. Move Size & Seasonality\nCharacterizing the magnitude and timing of dislocation events."),
    nbformat.v4.new_code_cell("""
# 7.1 Calculate Move Sizes and Hourly Seasonality
event_stats = []
prices = df["spot_close"].to_numpy()
timestamps = df["timestamp"].to_numpy()

for ev in events:
    start_idx = ev[0]
    end_idx = ev[-1]
    
    # Price Delta
    p_start = prices[start_idx]
    p_end = prices[end_idx]
    p_max = np.max(prices[start_idx:end_idx+1])
    p_min = np.min(prices[start_idx:end_idx+1])
    
    price_range = p_max - p_min
    
    # Timing
    ts = pd.to_datetime(timestamps[int(start_idx)])
    
    event_stats.append({
        "hour": ts.hour,
        "minute": ts.minute,
        "price_range": price_range,
        "abs_move": abs(p_end - p_start)
    })

df_ev = pd.DataFrame(event_stats)

print(f"Median Price Move (Range): ${df_ev['price_range'].median():.2f}")
print(f"Max Price Move: ${df_ev['price_range'].max():.2f}")

# Plot Hourly Distribution
hourly_counts = df_ev['hour'].value_counts().sort_index()
plt.figure(figsize=(10, 4))
hourly_counts.plot(kind='bar', color='orange')
plt.title("Dislocation Frequency by Hour (UTC)")
plt.xlabel("Hour")
plt.ylabel("Events")
plt.show()
"""),
    nbformat.v4.new_code_cell("""
# 7.2 News Correlation (FTMO Safety)
# Check for clustering at :00, :15, :30
df_ev['dist_to_quarter'] = df_ev['minute'].apply(lambda m: min(m % 15, 15 - (m % 15)))

# Define 'News' generally as within +/- 2 mins of quarter hour
news_events = df_ev[df_ev['dist_to_quarter'] <= 2]
random_flow = df_ev[df_ev['dist_to_quarter'] > 2]

print(f"News Correlated (Risk): {len(news_events)} events ({len(news_events)/len(df_ev)*100:.1f}%)")
print(f"Random Flow (Safe): {len(random_flow)} events ({len(random_flow)/len(df_ev)*100:.1f}%)")
""")
]

nb.cells.extend(cells_to_add)

with open(NB_PATH, 'w') as f:
    nbformat.write(nb, f)

print("Consolidated Sections 6 & 7 into notebook.")
