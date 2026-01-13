
import polars as pl
import time
from src.dtw_signal import SignalEngine
from src.bot import TradeExecutor
import os

def run_live_simulation():
    print("--- Starting Production Bot (Simulation Mode) ---")
    
    # 1. Initialize Components
    engine = SignalEngine()
    bot = TradeExecutor()
    
    # 2. Load "Live" Data Source (Replay)
    DATA_PATH = "eda/aligned_data.parquet"
    if not os.path.exists(DATA_PATH):
        DATA_PATH = "aligned_data.parquet"
        
    if not os.path.exists(DATA_PATH):
        print("Error: Data source not found.")
        return
        
    df = pl.read_parquet(DATA_PATH)
    print(f"Loaded {len(df)} bars for replay.")
    
    # 3. Event Loop
    # We speed up time for the demo
    
    count = 0
    signals_generated = 0
    
    # Slice last 5000 bars for a quick test run
    subset = df.tail(5000)
    
    # Slice last 5000 bars for a quick test run
    subset = df.tail(5000)
    
    # Simulation State
    active_trade = None # {"type": "LONG", "entry": 1234.5, "ts": ...}
    total_pnl = 0.0
    wins = 0
    losses = 0
    
    from src.config import TAKE_PROFIT, STOP_LOSS
    
    print(f"--- Simulating Trading (TP=${TAKE_PROFIT}, SL=${STOP_LOSS}) ---")

    for row in subset.iter_rows(named=True):
        ts = row["timestamp"]
        spot = row["spot_close"]
        fut = row["futures_close"]
        
        # 1. Manage Active Trade
        if active_trade:
            entry = active_trade["entry"]
            pnl = 0
            closed = False
            
            if active_trade["type"] == "LONG":
                current_pnl = spot - entry
                if current_pnl >= TAKE_PROFIT:
                    pnl = TAKE_PROFIT
                    closed = True
                    print(f"[{ts}] TP HIT (LONG): +${pnl:.2f}")
                elif current_pnl <= -STOP_LOSS:
                    pnl = -STOP_LOSS
                    closed = True
                    print(f"[{ts}] SL HIT (LONG): -${abs(pnl):.2f}")
                    
            elif active_trade["type"] == "SHORT":
                current_pnl = entry - spot
                if current_pnl >= TAKE_PROFIT:
                    pnl = TAKE_PROFIT
                    closed = True
                    print(f"[{ts}] TP HIT (SHORT): +${pnl:.2f}")
                elif current_pnl <= -STOP_LOSS:
                    pnl = -STOP_LOSS
                    closed = True
                    print(f"[{ts}] SL HIT (SHORT): -${abs(pnl):.2f}")
            
            if closed:
                total_pnl += pnl
                if pnl > 0: wins += 1
                else: losses += 1
                active_trade = None
        
        # 2. Update Engine
        sig = engine.update(ts, spot, fut)
        
        # 3. Handle Signals (Only if flat)
        if sig and sig["signal"] != "NEUTRAL" and active_trade is None:
            signals_generated += 1
            
            # Estimate Bid/Ask (Spread ~0.50)
            bid = spot - 0.25
            ask = spot + 0.25
            
            # IN PRODUCTION: We use bot.execute_signal which tries to limit.
            # IN SIMULATION: We assume FILL at Limit Price (Best Bid/Ask)
            # This is optimistic but matches our "Market Maker" intent.
            
            if sig["signal"] == "LONG":
                price = bid
                active_trade = {"type": "LONG", "entry": price, "ts": ts}
                print(f"[{ts}] ENTRY LONG @ {price:.2f} (Signal Lag: {sig['lag']:.2f})")
                
            elif sig["signal"] == "SHORT":
                price = ask
                active_trade = {"type": "SHORT", "entry": price, "ts": ts}
                print(f"[{ts}] ENTRY SHORT @ {price:.2f} (Signal Lag: {sig['lag']:.2f})")

        count += 1
        if count % 1000 == 0:
            print(f"... Processed {count} bars ...")
            
    print(f"\n--- Simulation Complete ---")
    print(f"Signals: {signals_generated}")
    print(f"Trades Closed: {wins + losses}")
    print(f"Wins: {wins} | Losses: {losses}")
    print(f"Win Rate: {wins/(wins+losses):.1%}" if (wins+losses) > 0 else "Win Rate: N/A")
    print(f"Total PnL: ${total_pnl:.2f}")

if __name__ == "__main__":
    run_live_simulation()
