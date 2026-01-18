"""
Titan Strategy Configuration
============================
Centralized parameters for Model Training, Signal Generation, and Portfolio Simulation.
"""

# --- DIRECTORIES ---
TICK_ROOT = '/Users/danielfisher/repositories/forex-directional-forecasting/data/tick'

# --- MODEL TRAINING ---
# Boost rounds, Learning Rate, etc.
LGB_PARAMS = {
    'objective': 'binary',
    'verbosity': -1,
    'learning_rate': 0.05,
    'seed': 42,
    'num_boost_round': 500
}

# --- SIGNAL GENERATION ---
# Buy Model
BUY_TARGET_BPS = 20.0       # Target gain for training (label=1 if gain > 20bps)
BUY_PROB_THRESHOLD = 0.70   # Min probability to generate a Buy signal

# Sell Model
SELL_TARGET_BPS = -15.0     # Target drop for training (label=1 if drop < -15bps)
SELL_PROB_THRESHOLD = 0.55  # Min probability to generate a Sell signal


# --- PORTFOLIO SIMULATION ---
MAX_CONCURRENT = 10000      # Unlimited Position Count
MAX_PER_PAIR = 10000        # Unlimited Per-Pair Count
# Note: User requested removal of limitations.

# Execution
FILL_RATE = 0.95            # simulated fill rate for Limit Orders
EXECUTION_MODE = 'LIMIT'

# Trade Management (Basis Points)
# Buy
BUY_TP_BPS = 20.0
BUY_SL_BPS = 30.0   # Restored to 30.0 (Original Validation) from 10.0 (Too tight)

# Sell
SELL_TP_BPS = -10.0     # Negative means price drop (profit)
SELL_SL_BPS = 50.0      # Positive means price rise (loss)

# Costs
COMMISSION_BPS = 0.5

# FTMO Spreads (Pips)
FTMO_SPREADS_PIPS = {
    'AUDJPY': 1.0, 'GBPJPY': 2.5, 'GBPUSD': 0.7, 'EURGBP': 0.3,
    'EURUSD': 0.1, 'USDCAD': 0.4, 'USDJPY': 0.8, 'NZDUSD': 1.0,
    'AUDUSD': 0.8, 'USDCHF': 1.2, 'EURJPY': 1.2
}
DEFAULT_SPREAD_PIPS = 1.0
