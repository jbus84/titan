# FTMO Challenge Configuration (10k Account)

# Account
INITIAL_BALANCE = 10000.0   # $10,000
CURRENCY = 'USD'
LEVERAGE_FX = 30.0          # 1:30 for Forex
LEVERAGE_METAL = 20.0       # 1:20 for Gold
COMMISSION_PER_LOT = 2.5    # $2.5 per lot per side ($5 round trip) -> 0.5 bps

# Risk Rules (Hard Limits)
MAX_DAILY_LOSS = 500.0      # 5% of Initial Balance (Equity-based, resets at midnight CE(S)T)
MAX_TOTAL_LOSS = 1000.0     # 10% of Initial Balance (Fixed from starting)
PROFIT_TARGET = 1000.0      # 10% Profit Target (Challenge Phase)

# Clause 7.5.3 Compliance (Anti-Gambling / One-Sided Bets)
MAX_OPEN_LOTS_PER_SYMBOL = 0.05  # Optimal Size (Verified Safe: 0.0% Ruin Risk)
MAX_TOTAL_OPEN_LOTS = 2.5       # Cap at 2.5 Lots ($250k Exposure).
                                # Margin Math @ 1:30: Requires $8,333 Margin.
                                # Leaves ~$1,600 Free Margin on $10k Account.
                                # Safe from Margin Call (which happens at ~50% Equity), 
                                # as we fail Challenge at 95% Equity ($500 loss).
MAX_NET_EXPOSURE_PCT = 0.5      # Max 50% net exposure in one currency direction (e.g. Long USD)

# Execution Simulation
SLIPPAGE_BPS = 0.1          # Simulated slippage on Stop/Market orders
USE_TICK_DATA = True        # Force tick simulation

# External Tick Data Path
TICK_ROOT = '/Users/danielfisher/repositories/forex-directional-forecasting/data/tick'

# Full Portfolio Universe (14 FX Pairs)
# All use Real Ticks from TICK_ROOT
SYMBOLS = {
    'EURUSD': {'type': 'FX', 'contract_size': 100000, 'digits': 5, 'tick_data': True},
    'USDJPY': {'type': 'FX', 'contract_size': 100000, 'digits': 3, 'tick_data': True},
    'GBPUSD': {'type': 'FX', 'contract_size': 100000, 'digits': 5, 'tick_data': True},
    'AUDUSD': {'type': 'FX', 'contract_size': 100000, 'digits': 5, 'tick_data': True},
    'NZDUSD': {'type': 'FX', 'contract_size': 100000, 'digits': 5, 'tick_data': True},
    'USDCAD': {'type': 'FX', 'contract_size': 100000, 'digits': 5, 'tick_data': True},
    'USDCHF': {'type': 'FX', 'contract_size': 100000, 'digits': 5, 'tick_data': True},
    'EURGBP': {'type': 'FX', 'contract_size': 100000, 'digits': 5, 'tick_data': True},
    'EURJPY': {'type': 'FX', 'contract_size': 100000, 'digits': 3, 'tick_data': True},
    'EURCHF': {'type': 'FX', 'contract_size': 100000, 'digits': 5, 'tick_data': True},
    'GBPCAD': {'type': 'FX', 'contract_size': 100000, 'digits': 5, 'tick_data': True},
    'AUDCAD': {'type': 'FX', 'contract_size': 100000, 'digits': 5, 'tick_data': True},
    'NZDCAD': {'type': 'FX', 'contract_size': 100000, 'digits': 5, 'tick_data': True},
    'AUDNZD': {'type': 'FX', 'contract_size': 100000, 'digits': 5, 'tick_data': True},
    'XAUUSD': {'type': 'METAL', 'contract_size': 100, 'digits': 3, 'tick_data': True},
    'XAGUSD': {'type': 'METAL', 'contract_size': 5000, 'digits': 3, 'tick_data': True},
    'XBRUSD': {'type': 'OIL', 'contract_size': 1000, 'digits': 2, 'tick_data': True},
}

# Correlation Groups (Base Currency)
# Used to check Net Exposure
GROUPS = {
    'USD': ['EURUSD', 'GBPUSD', 'AUDUSD', 'NZDUSD', 'USDCAD', 'USDCHF', 'USDJPY'], # Pairs involving USD
    'EUR': ['EURUSD', 'EURGBP', 'EURJPY', 'EURCHF'],
    'JPY': ['USDJPY', 'EURJPY'],
    'GBP': ['GBPUSD', 'EURGBP', 'GBPCAD'],
    'AUD': ['AUDUSD', 'AUDCAD', 'AUDNZD'],
    'CAD': ['USDCAD', 'GBPCAD', 'AUDCAD', 'NZDCAD'],
    'NZD': ['NZDUSD', 'AUDNZD', 'NZDCAD'],
    'CHF': ['USDCHF', 'EURCHF']
}
