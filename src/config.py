
# Production Bot Configuration

# Data Source
DATA_DIR = "data/live" # Placeholder for live data buffer

# DTW Parameters (Optimized for Volume)
WINDOW_SIZE = 15     # 15 Minute Rolling Window
STEP = 1             # Check every 1 Minute
Z_SCORE_THRESHOLD = 0.5  # Regime B Threshold

# Execution parameters
ORDER_TYPE = "LIMIT" # Mandatory Limit Order
LIMIT_TIMEOUT = 5    # Seconds to wait for fill before cancelling
MAX_SLIPPAGE = 0.10  # Max allowable slippage from signal price (if chasing)

# Risk Management
STOP_LOSS = 5.0      # USD per ounce
TAKE_PROFIT = 20.0   # $/oz (Trend Capture 4:1)ounce
MAX_DRAWDOWN_PCT = 0.05 # 5% Hard Stop
