# Titan Strategy Configuration
# Validated by WFO (2019-2025)

# --- Strategy Parameters ---
PROB_THRESHOLD = 0.70       # LightGBM Probability Cutoff
HOLD_PERIOD_HOURS = 4       # Max hold duration
TIME_EXIT_BARS = 16         # 4 hours / 15 min bars

# --- Risk Management (Basis Points) ---
TAKE_PROFIT_BPS = 20.0      # +0.20%
STOP_LOSS_BPS = 30.0        # -0.30%
SLIPPAGE_BPS = 0.0          # Assumed internal model pricing (Mid-to-Mid)

# --- Universe ---
PAIRS_INCLUDED = [
    'GBPUSD', 'EURUSD', 'USDJPY', 'AUDUSD', 'USDCAD'
    # Add others as needed
]

PAIRS_EXCLUDED = [
    'USDCHF',  # Intervention / Manipulation risk
    'EURCHF',  # Peg risk
    'AUDNZD'   # Mean reverting chop, kills trend models
]

# --- Time Filters ---
# UTC Hours to AVOID opening trades
AVOID_HOURS = [13, 23] # 13:00 (Pre-NY lull), 23:00 (Rollover)

# --- Feature Engineering ---
lags = [1, 4, 8, 12, 16, 24, 32, 48, 96] # 15m steps (96 = 24h)
