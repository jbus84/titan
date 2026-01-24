"""
Titan Strategy Configuration
============================
Centralized parameters for Model Training, Signal Generation, and Portfolio Simulation.
"""

# --- DIRECTORIES ---
TICK_ROOT = '/Users/danielfisher/repositories/forex-directional-forecasting/data/tick'

# Optimized Hyperparameters from Optuna Robust Study
LGB_PARAMS_BUY = {
    'objective': 'multiclass',
    'num_class': 3,
    'verbosity': -1,
    'boosting_type': 'gbdt',
    'seed': 42,
    'learning_rate': 0.0276,
    'num_leaves': 120,
    'max_depth': 11,
    'min_child_samples': 44,
    'feature_fraction': 0.543,
    'bagging_fraction': 0.814,
    'bagging_freq': 7,
    'lambda_l1': 0.0207,
    'lambda_l2': 0.0261,
    'n_jobs': -1,
    'class_weight': {0: 2.0328, 1: 3.8736, 2: 0.5435}
}

LGB_PARAMS_SELL = {
    'objective': 'multiclass',
    'num_class': 3,
    'verbosity': -1,
    'boosting_type': 'gbdt',
    'seed': 42,
    'learning_rate': 0.0258,
    'num_leaves': 106,
    'max_depth': 10,
    'min_child_samples': 25,
    'feature_fraction': 0.577,
    'bagging_fraction': 0.865,
    'bagging_freq': 6,
    'lambda_l1': 2.970,
    'lambda_l2': 0.212,
    'n_jobs': -1,
    'class_weight': {0: 2.0328, 1: 3.8736, 2: 0.5435}
}

LGB_PARAMS = LGB_PARAMS_BUY # Legacy fallback

# --- SIGNAL GENERATION# Signal Generation
# Buy Model
BUY_TARGET_BPS = 5.0        # Precision Alignment (Matches Breakthrough TP)
BUY_PROB_THRESHOLD = 0.65   # Adjusted for Class Weights (0.50 -> 0.65)

# Sell Model
SELL_TARGET_BPS = -5.0      # Precision Alignment (Matches Breakthrough TP)
SELL_PROB_THRESHOLD = 0.65  # Adjusted for Class Weights (0.50 -> 0.65)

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
LOT_SIZE = 0.10             # Testing aggressive lot size (User Request)

# Trade Management (Basis Points)
# Buy
BUY_TP_BPS = 5.0        # 5.0 BPS Breakthrough Optimization
BUY_SL_BPS = 100.0      # 100.0 BPS Defensive Stop

# Sell
SELL_TP_BPS = -5.0      # 5.0 BPS Breakthrough Optimization
SELL_SL_BPS = 100.0     # 100.0 BPS Defensive Stop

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
