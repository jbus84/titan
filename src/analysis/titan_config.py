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
BUY_PROB_THRESHOLD = 0.65   # Experiment: 0.65 (High Volume) + 0.02 Lots (Safe)?

# Sell Model
SELL_TARGET_BPS = -15.0     # Target drop for training (label=1 if drop < -15bps)
SELL_PROB_THRESHOLD = 0.55  # Min probability to generate a Sell signal

# --- EXCLUSIONS ---
# Toxic Pairs identified during optimization (Negative Expectancy)
EXCLUDED_PAIRS = ['EURGBP', 'GBPUSD', 'EURUSD']

# --- PORTFOLIO SIMULATION ---
MAX_CONCURRENT = 10000      # Unlimited Position Count
MAX_PER_PAIR = 10000        # Unlimited Per-Pair Count
# Note: User requested removal of limitations.

# Execution
FILL_RATE = 0.95            # simulated fill rate for Limit Orders
EXECUTION_MODE = 'LIMIT'
USE_KELLY_SIZING = False    # False = Flat Sizing (1.0). True = Kelly-Lite. Start False for max PnL.
LOT_SIZE = 0.05             # Final Optimal Lot Size for FTMO Challenge

# Trade Management (Basis Points)
# Buy
BUY_TP_BPS = 10.0       # Optimized to 10.0 (Matches Sell TP, Highest Pass Rate)
BUY_SL_BPS = 40.0   # Optimized to 40.0 (Improved Pass Rate 33% -> 42%)

# Sell
SELL_TP_BPS = -10.0     # Negative means price drop (profit)
SELL_SL_BPS = 40.0      # Reverted to 40.0 (Safety First, EV still positive)

# Costs
COMMISSION_BPS = 0.5    # $5 round trip per lot = 0.5 bps

# --- DYNAMIC TP/SL SCALING ---
DYNAMIC_TPSL = False        # DISABLED - Experiments showed worse performance
TPSL_SCALE_MIN = 0.5        # Minimum scaling factor
TPSL_SCALE_MAX = 2.0        # Maximum scaling factor

# --- MODEL-PREDICTED TP (Phase 3) ---
MODEL_PREDICTED_TP = False  # DISABLED - All experiments failed, fixed TP=20 is optimal
MIN_PREDICTED_TP = 10.0     # Minimum TP threshold (bps)
TP_DISCOUNT = 0.8           # Discount factor: TP = predicted_excursion * 0.8

# --- CONFIDENCE-SCALED TP (Phase 4) ---
CONFIDENCE_SCALED_TP = False # DISABLED - Good (+23k) but baseline (+25k) is better
# Formula: TP = base_TP × (1 + (prob - threshold) × scale_factor)
# Higher confidence → wider TP to capture more upside
CONFIDENCE_SCALE_FACTOR = 1.5  # e.g., prob=0.90 → TP × 1.3; prob=0.70 → TP × 1.0

# FTMO Spreads (Pips)
FTMO_SPREADS_PIPS = {
    'AUDJPY': 1.0, 'GBPJPY': 2.5, 'GBPUSD': 0.7, 'EURGBP': 0.3,
    'EURUSD': 0.1, 'USDCAD': 0.4, 'USDJPY': 0.8, 'NZDUSD': 1.0,
    'AUDUSD': 0.8, 'USDCHF': 1.2, 'EURJPY': 1.2
}
DEFAULT_SPREAD_PIPS = 1.0
