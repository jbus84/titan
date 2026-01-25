
"""
Titan Strategy Configuration
============================
Centralized parameters for the Parallel Ensemble Strategy.
Defines the 3-Model production architecture.
"""

# --- DIRECTORIES ---
TICK_ROOT = '/Users/danielfisher/repositories/forex-directional-forecasting/data/tick'
MODEL_DIR = 'models/production_cascade'

# --- PARALLEL ENSEMBLE CONFIGURATION ---
# The bot runs these models in parallel.
# If multiple fire, we stack positions (subject to Risk Limits).

MODELS = [
    {
        "name": "vel_10",
        "description": "Momentum Engine",
        "file": "vel_10.joblib",
        "type": "velocity",
        # Signal Logic
        "threshold": 0.60,          # MAX PRECISION for 2025 (63.6% Realistic WR)
        # Regime Gate (High Velocity)
        "regime": {
            "dur_5bps_max": 3.3,
            "dur_3bps_max": 2.5,
            "dur_5bps_min": 0.0,
            "min_efficiency": 0.010, # Strict Persistence Filter
        },
        # Execution Filters
        "max_spread_pips": 1.2,     # Robust to standard spreads
        # Trade Params
        "tp_bps": 10.0,
        "sl_bps": 10.0,
    },
    {
        "name": "vel_5",
        "description": "Cash Flow Engine",
        "file": "vel_5.joblib",
        "type": "velocity",
        # Signal Logic
        "threshold": 0.60,          # Optimized for Consistency
        # Regime Gate (High Velocity)
        "regime": {
            "dur_5bps_max": 3.3,
            "dur_3bps_max": 2.5,
            "dur_5bps_min": 0.0,
            "min_efficiency": 0.005, # Mid-level Persistence Filter
        },
        # Execution Filters
        "max_spread_pips": 0.6,     # STRICT: Only trades tight spreads
        # Trade Params
        "tp_bps": 5.0,
        "sl_bps": 5.0,
    },
    {
        "name": "rev_5",
        "description": "Reversion Sniper",
        "file": "rev_5.joblib",
        "type": "reversion",
        # Signal Logic
        "threshold": 0.56,          # Audit: 72.7% Precision
        # Regime Gate (Mean Reversion)
        "regime": {
            "dur_5bps_max": 4.3,
            "dur_3bps_max": 2.5,    # (Note: dur_3bps also low in MR usually)
            "dur_5bps_min": 3.3,    # Must be slower than Vel
        },
        # Execution Filters
        "max_spread_pips": 1.0,     # Standard tolerance
        # Trade Params
        "tp_bps": 5.0,
        "sl_bps": 5.0,
    }
]

# --- PORTFOLIO RISK MANAGEMENT ---
INITIAL_BALANCE = 100000.0

# Execution
EXECUTION_MODE = 'LIMIT'
FILL_RATE_ASSUMPTION = 0.95
LOT_SIZE_PER_SIGNAL = 0.10      # Stacked volume: 2 signals = 0.20 lots

# Limits
MAX_OPEN_POSITIONS = 5          # Hard Cap on Stacking
MAX_DAILY_LOSS_USD = 5000.0     # 5% of 100k
MAX_SPREAD_TOLERANCE_HARD = 2.0 # Kill switch for all models if spread > 2

# Commission (for Simulation/PnL Calc)
COMMISSION_BPS = 0.5            # Round trip transaction cost

# Global Timeouts
TIMEOUT_MINUTES = 120           # 2 Hour Hard Stop (8 Bars)
NEWS_BUFFER_MINUTES = 30        # No entry 30m before/after high impact news

# --- LEGACY PARAMS (Keeping for syntax compatibility if needed temporarily) ---
BUY_PROB_THRESHOLD = 0.50 
EXCLUDED_PAIRS = []
