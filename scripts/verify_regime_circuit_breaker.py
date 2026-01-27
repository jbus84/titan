
import polars as pl
import pandas as pd
import joblib
import numpy as np
import os
import sys
from datetime import datetime, timezone

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    from src.strategy.news_filter import NewsFilter
    from src.strategy.ftmo_sim import precompute_trade_outcomes
except ImportError:
    print("Run from root")
    sys.exit(1)

def load_models_for_year(year):
    model_dir = f"models/wfo/{year}"
    if not os.path.exists(model_dir):
        print(f"Model dir not found: {model_dir}")
        return None
    
    fleet_config = [
        ("EURGBP", "is_MeanReversion", 100),
        ("GBPUSD", "is_HighVelocity",  100),
        ("EURUSD", "is_HighVelocity",  100),
        ("USDJPY", "is_SlowDiffusion", 100),
        ("USDCAD", "is_HighVelocity",  100),
        ("USDCHF", "is_StickyChop",    100),
    ]
    models = {}
    for pair, reg_col, N in fleet_config: 
        # Filename format check: eurgbp_meanreversion_st100_buy.joblib
        base = f"{pair.lower()}_{reg_col.split('_')[1].lower()}_st{N}"
        try:
            models[base] = {
                'buy': joblib.load(f"{model_dir}/{base}_buy.joblib"),
                'sell': joblib.load(f"{model_dir}/{base}_sell.joblib")
            }
        except Exception as e:
            # print(f"Failed to load {base}: {e}")
            pass
    return models

def generate_trades(year, df, models, th=0.52):
    """Generate the full list of theoretical trades (Paper Trades) for the year."""
    print(f"Generating signals for {year}...")
    start_dt = datetime(year, 1, 1, tzinfo=timezone.utc)
    end_dt = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    
    audit_df = df.filter((pl.col("timestamp") >= start_dt) & (pl.col("timestamp") < end_dt))
    
    # News Filter
    nf = NewsFilter()
    audit_df = nf.apply_filter(audit_df)
    audit_df = audit_df.filter(pl.col('news_restricted') == False)
    
    router_map = {
        "EURGBP": "eurgbp_meanreversion_st100",
        "GBPUSD": "gbpusd_highvelocity_st100",
        "EURUSD": "eurusd_highvelocity_st100",
        "USDJPY": "usdjpy_slowdiffusion_st100",
        "USDCAD": "usdcad_highvelocity_st100",
        "USDCHF": "usdchf_stickychop_st100"
    }
    
    N = 100
    candidates = []
    
    for pair, model_base in router_map.items():
        if model_base not in models: continue
        
        # Regime Logic
        if "highvelocity" in model_base: reg_col = "is_HighVelocity"
        elif "meanreversion" in model_base: reg_col = "is_MeanReversion"
        elif "slowdiffusion" in model_base: reg_col = "is_SlowDiffusion"
        elif "stickychop" in model_base: reg_col = "is_StickyChop"
        else: reg_col = "is_HighVelocity"
        
        mask = (audit_df['pair'] == pair) & (audit_df[reg_col] == True)
        pdf = audit_df.filter(mask).to_pandas()
        
        if len(pdf) == 0: continue
        
        feature_cols = models[model_base]['buy'].feature_name_
        # Ensure cols exist
        missing = [c for c in feature_cols if c not in pdf.columns]
        if missing: continue 
            
        X = pdf[feature_cols].fillna(0)
        
        probs_buy = models[model_base]['buy'].predict_proba(X)
        probs_sell = models[model_base]['sell'].predict_proba(X)
        
        for row, p_buy, p_sell in zip(pdf.itertuples(), probs_buy, probs_sell):
            p_win_b = p_buy[1]
            p_win_s = p_sell[1]
            p_loss_b = p_buy[0]
            p_loss_s = p_sell[0]
            
            barrier_inf = 1000.0
            
            # INVERSE CONSENSUS LOGIC
            if (p_win_b > th) and (p_loss_s > th):
                candidates.append({
                    'pair': pair, 'time': row.timestamp, 'price': row.close,
                    'type': 'SELL', 
                    'tp': barrier_inf, 'sl': barrier_inf, 
                    'timeout_hours': N/4.0, 'yyyymm': row.timestamp.strftime('%Y%m')
                })
            elif (p_win_s > th) and (p_loss_b > th):
                candidates.append({
                    'pair': pair, 'time': row.timestamp, 'price': row.close,
                    'type': 'BUY', 
                    'tp': barrier_inf, 'sl': barrier_inf, 
                    'timeout_hours': N/4.0, 'yyyymm': row.timestamp.strftime('%Y%m')
                })

    if not candidates:
        return []
        
    print(f"  Simulating {len(candidates)} candidates...")
    trades = precompute_trade_outcomes(candidates)
    return trades

def run_circuit_breaker_simulation():
    print("=== REGIME CIRCUIT BREAKER VERIFICATION ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Add Regime Columns
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("is_MeanReversion"),
        ((pl.col("avg_dur_5bps") > 7.0) | (pl.col("avg_dur_3bps") > 4.0)).alias("is_StickyChop"),
        ((pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9))).alias("is_SlowDiffusion"),
    ])
    
    # Load Labels for completeness (though generate_trades handles filtering)
    
    years = [2022, 2025]
    
    for year in years:
        models = load_models_for_year(year)
        if not models:
            print(f"Skipping {year} - No models")
            continue
            
        trades = generate_trades(year, df, models)
        if not trades:
            print(f"No trades for {year}")
            continue
            
        # === EVENT DRIVEN SIMULATION ===
        
        # Create Events
        # Entry Event: (time, 'ENTRY', trade_idx)
        # Exit Event: (time, 'EXIT', trade_idx, result_bool, net_pnl)
        
        events = []
        for i, t in enumerate(trades):
            # Calculate Net PnL and Win Result
            net_pnl = t['gross_pnl_bps'] - 0.5
            is_win = net_pnl > 0
            
            entry_time = pd.to_datetime(t['time'], utc=True)
            exit_time = pd.to_datetime(t['sim_exit_time'], utc=True)
            
            events.append({
                'time': entry_time, 'type': 'ENTRY', 'idx': i, 
                'pnl': net_pnl # Needed for recording paper outcome potentially? No, waiting for exit.
            })
            events.append({
                'time': exit_time, 'type': 'EXIT', 'idx': i,
                'pnl': net_pnl, 'is_win': is_win
            })
            
        # Sort events by time
        events.sort(key=lambda x: x['time'])
        
        # State
        paper_pnl = 0.0
        strategy_pnl = 0.0
        
        window_size = 50
        history_wins_inverse = [] # 1 if Inverse Won, 0 if Inverse Lost
        
        # Polarity: 1 = Inverse, -1 = Direct
        current_polarity = 1 
        
        trades_inverse = 0
        trades_direct = 0
        trades_blocked = 0 # Gray zone if we add one
        
        # Parameters for Hysteresis
        # If Inverse WR < 0.40 -> Switch to Direct
        # If Inverse WR > 0.60 -> Switch to Inverse
        # Note: Direct WR = 1 - Inverse WR.
        # So if Inv WR is 0.30, Direct WR is 0.70.
        
        THRESHOLD_TO_DIRECT = 0.42
        THRESHOLD_TO_INVERSE = 0.58
        
        for e in events:
            if e['type'] == 'ENTRY':
                # Check Adaptive Polarity
                
                if len(history_wins_inverse) < window_size:
                    # Default to Inverse
                    decision = 1
                else:
                    inv_wr = sum(history_wins_inverse[-window_size:]) / window_size
                    
                    if current_polarity == 1: # Currently Inverse
                        if inv_wr < THRESHOLD_TO_DIRECT:
                            current_polarity = -1
                            # print(f"  [Switch -> DIRECT] at {e['time']} (Inv WR: {inv_wr:.2f})")
                    elif current_polarity == -1: # Currently Direct
                        if inv_wr > THRESHOLD_TO_INVERSE:
                            current_polarity = 1
                            # print(f"  [Switch -> INVERSE] at {e['time']} (Inv WR: {inv_wr:.2f})")
                    
                    decision = current_polarity
                
                # Record decision
                trades[e['idx']]['polarity'] = decision
                    
            elif e['type'] == 'EXIT':
                # Determine outcome of INVERSE logic (Paper)
                pnl_inverse = e['pnl']
                win_inverse = 1 if e['is_win'] else 0
                
                # Update Paper Stats (Always Inverse History)
                paper_pnl += pnl_inverse
                history_wins_inverse.append(win_inverse)
                
                # Update Strategy PnL based on Polarity at Entry
                entry_polarity = trades[e['idx']].get('polarity', 1)
                
                if entry_polarity == 1:
                    strategy_pnl += pnl_inverse
                    trades_inverse += 1
                else: # Direct
                    # PnL is opposite of Inverse (approx, ignoring spread impact difference? No, spread is paid regardless)
                    # Wait, if Inverse trade was "SELL", Direct trade is "BUY".
                    # If SELL PnL = (Entry - Exit) - Spread
                    # BUY PnL = (Exit - Entry) - Spread = - (Entry - Exit) - Spread
                    # So Direct PnL = -Gross_Inverse - Spread
                    # Inverse Net = Gross_Inverse - Spread
                    # So Direct Net = (-Gross_Inverse) - Spread
                    # = - (Inverse Net + Spread) - Spread = -Inverse_Net - 2*Spread?
                    # Let's be precise.
                    # PnL Inverse = G - C
                    # PnL Direct = -G - C
                    # So PnL Direct = - (PnL Inverse + C) - C = -PnL_Inverse - 2C.
                    # Actually, let's just use -e['pnl'] - 1.0 (assuming 0.5 cost was applied)
                    # Inverse Net = Gross - 0.5
                    # Direct Gross = -Gross
                    # Direct Net = -Gross - 0.5
                    # Direct Net = -(Inverse Net + 0.5) - 0.5 = -Inverse Net - 1.0
                    
                    strategy_pnl += (-pnl_inverse - 1.0) 
                    trades_direct += 1
                    
        print(f"\n--- {year} Results (Adaptive Polarity) ---")
        print(f"Paper PnL (Inverse): {paper_pnl:10.2f} BPS ({len(trades)} trades)")
        print(f"Strategy PnL:        {strategy_pnl:10.2f} BPS (Inv: {trades_inverse}, Dir: {trades_direct})")
        print(f"Improvement:         {strategy_pnl - paper_pnl:+10.2f} BPS")

if __name__ == "__main__":
    run_circuit_breaker_simulation()
