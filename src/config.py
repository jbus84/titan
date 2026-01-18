"""
Titan Strategy Configuration
============================
Validated by WFO (2019-2025)
Total PnL: +26,315 bps

This configuration file serves as the single source of truth for the Titan Strategy.
"""

# --- DIRECTORIES ---
TICK_ROOT = '/Users/danielfisher/repositories/forex-directional-forecasting/data/tick'

# --- UNIVERSE ---
# Major pairs typically traded. 
# Note: WFO filters logically, but this list defines the intent.
PAIRS_INCLUDED = [
    'AUDJPY', 'AUDUSD', 'EURGBP', 'EURJPY', 'EURUSD', 
    'GBPJPY', 'GBPUSD', 'NZDUSD', 'USDCAD', 'USDJPY'
]

PAIRS_EXCLUDED = [
    'USDCHF',  # Intervention / Manipulation risk
    'EURCHF',  # Peg risk
    'AUDNZD'   # Mean reverting chop, kills trend models
]

# --- MODEL PARAMETERS (LightGBM) ---
LGB_PARAMS = {
    'objective': 'binary',
    'verbosity': -1,
    'learning_rate': 0.05,
    'seed': 42,
    'num_boost_round': 500
}

# --- SIGNAL GENERATION ---
# Buy Model (Trend Following)
BUY_TARGET_BPS = 20.0       # Target gain for training (label=1 if gain > 20bps)
BUY_PROB_THRESHOLD = 0.70   # Min probability to generate a Buy signal

# Sell Model (Mean Reversion / Hedging)
SELL_TARGET_BPS = -15.0     # Target drop for training (label=1 if drop < -15bps)
SELL_PROB_THRESHOLD = 0.55  # Min probability to generate a Sell signal


# --- PORTFOLIO MANAGEMENT ---
# Validated Settings: Unlimited Concurrency captures maximum alpha.
MAX_CONCURRENT = 10000      # Unlimited Position Count (Active Trades)
MAX_PER_PAIR = 10000        # Unlimited Per-Pair Count (Pyramiding Allowed)

# Execution Settings
EXECUTION_MODE = 'LIMIT'    # 'LIMIT' or 'MARKET'
FILL_RATE = 0.95            # Simulated fill rate for Limit Orders (0.95 = 95%)
USE_DYNAMIC_SPREADS = True  # If True, uses actual historical Ask-Bid spread for costs

# Trade Management (Basis Points)
# Buy Trade
BUY_TP_BPS = 20.0           # Take Profit (+20 bps)
BUY_SL_BPS = 30.0           # Stop Loss (-30 bps) - CRITICAL: Do not lower.

# Sell Trade
SELL_TP_BPS = -10.0         # Take Profit (-10 bps drop)
SELL_SL_BPS = 50.0          # Stop Loss (+50 bps rise)

# Time Management
HOLD_PERIOD_HOURS = 4       # Max hold duration before Time Exit
TIME_EXIT_BARS = 16         # 4 hours / 15 min bars

# Time Filters (UTC)
AVOID_HOURS = [13, 23]      # 13:00 (Pre-NY lull), 23:00 (Rollover)

# --- DYNAMIC TP/SL SCALING ---
DYNAMIC_TPSL = False        # DISABLED - Experiments showed worse performance
TPSL_SCALE_MIN = 0.5        # Minimum scaling factor (unused when DYNAMIC_TPSL=False)
TPSL_SCALE_MAX = 2.0        # Maximum scaling factor (unused when DYNAMIC_TPSL=False)

# --- COSTS ---
COMMISSION_BPS = 0.5        # Round-trip Commission per side (approx)

# Default Spreads (Fallback / Reference)
FTMO_SPREADS_PIPS = {
    'AUDJPY': 1.0, 'GBPJPY': 2.5, 'GBPUSD': 0.7, 'EURGBP': 0.3,
    'EURUSD': 0.1, 'USDCAD': 0.4, 'USDJPY': 0.8, 'NZDUSD': 1.0,
    'AUDUSD': 0.8, 'USDCHF': 1.2, 'EURJPY': 1.2
}
DEFAULT_SPREAD_PIPS = 1.0
