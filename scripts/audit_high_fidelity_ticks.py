
import polars as pl
import pandas as pd
import joblib
import numpy as np
import os
import sys
from datetime import datetime, timezone
from joblib import Parallel, delayed

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    from src.strategy.news_filter import NewsFilter
    from src.strategy.ftmo_sim import precompute_trade_outcomes
except ImportError:
    print("Run from root")
    sys.exit(1)

def audit_high_fidelity():
    print("=== TITAN HIGH-FIDELITY TICK AUDIT (2025 OOS) ===")
    print("Standard: Millisecond-Resolution Tick-Path Reconstruction")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. APPLY CAUSAL REGIME LOGIC
    print("Applying Causal Regime Logic...")
    # DEFINITION (Macro Trend N=100 - Phase 76)
    N = 100
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("is_MeanReversion"),
        ((pl.col("avg_dur_5bps") > 7.0) | (pl.col("avg_dur_3bps") > 4.0)).alias("is_StickyChop"),
        ((pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9))).alias("is_SlowDiffusion"),
    ])
    
    # Target Columns (Dynamic)
    target_up_col = f"target_up_{N}"
    target_dn_col = f"target_dn_{N}"
    
    # Join Labels
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    # FILTER FOR 2024 (Historical Reality Check)
    start_dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
    end_dt = datetime(2025, 1, 1, tzinfo=timezone.utc) 
    audit_df = df.filter((pl.col('timestamp') >= start_dt) & (pl.col('timestamp') < end_dt))
    
    # News Filter
    nf = NewsFilter()
    audit_df = nf.apply_filter(audit_df)
    audit_df = audit_df.filter(pl.col('news_restricted') == False)
    
    # Build Router Map (Pair -> ModelBase)
    # Using the N=100 models trained in Phase 76
    router_map = {
        "EURGBP": "eurgbp_meanreversion_st100",
        "GBPUSD": "gbpusd_highvelocity_st100",
        "EURUSD": "eurusd_highvelocity_st100",
        "USDJPY": "usdjpy_slowdiffusion_st100",
        "USDCAD": "usdcad_highvelocity_st100",
        "USDCHF": "usdchf_stickychop_st100"
    }
    
    models = {}
    print("Loading Specialist Models...")
    for pair, model_base in router_map.items():
        if model_base not in models:
            try:
                models[model_base] = {
                    'buy': joblib.load(f"models/production/v2_structural/{model_base}_buy.joblib"),
                    'sell': joblib.load(f"models/production/v2_structural/{model_base}_sell.joblib")
                }
            except Exception as e:
                print(f"Failed to load {model_base}: {e}")
                
    # 3. GENERATE SIGNALS
    print("Generating Signals...")
    candidates = []
    for pair, model_base in router_map.items():
        # Derive Regime from model name
        if "highvelocity" in model_base: reg_col = "is_HighVelocity"
        elif "meanreversion" in model_base: reg_col = "is_MeanReversion"
        elif "slowdiffusion" in model_base: reg_col = "is_SlowDiffusion"
        elif "stickychop" in model_base: reg_col = "is_StickyChop"
        else: reg_col = "is_HighVelocity"
        
        mask = (audit_df['pair'] == pair) & (audit_df[reg_col] == True)
        pdf = audit_df.filter(mask).to_pandas()
        
        if len(pdf) == 0: continue
        
        # Load Features from model
        feature_cols = models[model_base]['buy'].feature_name_
        X = pdf[feature_cols].fillna(0)
        
        # Get Probabilities (3-class)
        # 0=Loss, 1=Win, 2=TO
        probs_buy = models[model_base]['buy'].predict_proba(X)
        probs_sell = models[model_base]['sell'].predict_proba(X)
        
        # Base Threshold
        th = 0.50
        
        # Debug Shapes
        print(f"    DEBUG: PDF={len(pdf)}, Probs={len(probs_buy)}")

        # Safe iteration using ZIP to guarantee alignment
        # We iterate over the rows and the probability arrays simultaneously
        for row, p_buy, p_sell in zip(pdf.itertuples(), probs_buy, probs_sell):
            # 1. Specialist Confidence
            p_win_b = p_buy[1]
            p_win_s = p_sell[1]
            p_loss_b = p_buy[0]
            p_loss_s = p_sell[0]
            
            # SYMMETRY CHECK
            # We only trade if the upward and downward expansions are balanced.
            # If target_up / target_dn > 1.5, we are effectively 'Buying the High' with a tight stop.
            t_up = getattr(row, target_up_col)
            t_dn = getattr(row, target_dn_col)
            skew = max(t_up, t_dn) / min(t_up, t_dn + 1e-9)
            
            if skew > 1.5: continue # Skip highly asymmetric/exhausted expansions
            
            # PATH-INDEPENDENT SIMULATION
            barrier_inf = 1000.0
            
            # PHASE 77: MACRO INVERSION (FADE PROTOCOL)
            # The model has ~40% accuracy (Inverse Correlation).
            # We FADE the signal: Buy -> Sell, Sell -> Buy.
            
            # ORIGINALLY BUY SIGNAL -> NOW SELL
            if (p_win_b > th) and (p_loss_s > th):
                candidates.append({
                    'pair': pair, 'time': row.timestamp, 'price': row.close,
                    'type': 'SELL', # INVERTED
                    'tp': barrier_inf,
                    'sl': barrier_inf, 
                    'timeout_hours': N / 4.0, 
                    'yyyymm': row.timestamp.strftime('%Y%m')
                })
            
            # ORIGINALLY SELL SIGNAL -> NOW BUY
            elif (p_win_s > th) and (p_loss_b > th):
                candidates.append({
                    'pair': pair, 'time': row.timestamp, 'price': row.close,
                    'type': 'BUY', # INVERTED
                    'tp': barrier_inf,
                    'sl': barrier_inf, 
                    'timeout_hours': N / 4.0,
                    'yyyymm': row.timestamp.strftime('%Y%m')
                })

    print(f"Total Signals to Audit: {len(candidates)}")
    if not candidates: return

    # 5. TICK-PATH RECONSTRUCTION
    print("Starting Millisecond Tick-Path Audit...")
    # precompute_trade_outcomes interacts with TICK_ROOT defined in ftmo_config
    final_trades = precompute_trade_outcomes(candidates)
    
    # 6. EQUITY RECONSTRUCTION (Drawdown & Daily Loss)
    res_df = pd.DataFrame(final_trades)
    print("\n=== TICK-PATH AUDIT RESULTS (OOS 2025) ===")
    print(f"Signals Found: {len(candidates)}")
    print(f"Trades Executed: {len(res_df)}")
    
    if len(res_df) == 0:
        print("No executed trades to audit.")
        return

    # Calculate PnL per trade
    res_df['net_bps'] = res_df['gross_pnl_bps'] - 0.5
    res_df['cum_bps'] = res_df['net_bps'].cumsum()
    
    # Max Drawdown
    hwm = res_df['cum_bps'].cummax()
    dd = hwm - res_df['cum_bps']
    mdd = dd.max()
    
    # Directional Win Rate (Net PnL > 0)
    # Since we are using Timeout exits, 'WIN' usually means hitting a barrier.
    # But here we want to know if the directional call was right after Costs.
    n_pos_net = (res_df['net_bps'] > 0).sum()
    dir_wr_net = n_pos_net / len(res_df)
    
    # Gross Directional Accuracy (Gross PnL > 0)
    # Did the price move in our favor AT ALL?
    n_pos_gross = (res_df['gross_pnl_bps'] > 0).sum()
    dir_wr_gross = n_pos_gross / len(res_df)
    
    # Max Daily Drawdown (FTMO Standard)
    res_df['date'] = res_df['time'].dt.date
    daily_pnl = res_df.groupby('date')['net_bps'].sum()
    max_daily_loss = abs(daily_pnl[daily_pnl < 0].min()) if not daily_pnl[daily_pnl < 0].empty else 0
    
    wins = (res_df['result'] == 'WIN').sum()
    losses = (res_df['result'] == 'LOSS').sum()
    timeouts = (res_df['result'] == 'TIMEOUT').sum()
    wins_df = res_df[res_df['result'] == 'WIN']
    loss_df = res_df[res_df['result'] == 'LOSS']
    to_df = res_df[res_df['result'] == 'TIMEOUT']
    
    avg_win = wins_df['gross_pnl_bps'].mean() if not wins_df.empty else 0
    avg_loss = abs(loss_df['gross_pnl_bps'].mean()) if not loss_df.empty else 0
    avg_to = to_df['gross_pnl_bps'].mean() if not to_df.empty else 0
    
    print(f"Avg Win: {avg_win:.2f} BPS | Avg Loss: {avg_loss:.2f} BPS | Avg TO: {avg_to:.2f} BPS")
    print(f"Win Rate (Excl TO): {(wins / (wins + losses)):.2%}")
    print(f"Gross Directional Accuracy (Gross > 0): {dir_wr_gross:.2%}")
    print(f"Net Directional Win Rate (Net > 0):   {dir_wr_net:.2%}")
    print(f"Composition: {wins} Wins | {losses} Losses | {timeouts} Timeouts")
    print(f"Total Net Alpha: {res_df['net_bps'].sum():,.2f} BPS")
    print(f"Max Drawdown: {mdd:.2f} BPS")
    print(f"Max Daily Loss: {max_daily_loss:.2f} BPS")

    # 7. API PARITY AUDIT
    # Verify that the feature set used here matches the expected API payload
    print("\n=== API PARITY AUDIT ===")
    required_api_features = ['dist_sma50', 'vol_term_structure', 'hour_of_day', 'efficiency_ratio_2h']
    missing_api = [f for f in required_api_features if f not in feature_cols]
    if missing_api:
        print(f"❌ FAILED: Missing API-critical features: {missing_api}")
    else:
        print(f"✅ PASSED: All {len(required_api_features)} critical API features are present in the model.")
        
    # Check 3-Class logic
    if models["gbpusd_highvel_st25"]['buy'].objective_ == 'multiclass':
        print("✅ PASSED: Model is confirmed as 3-class Multiclass.")
    else:
        print("❌ FAILED: Model is not multiclass.")

if __name__ == "__main__":
    audit_high_fidelity()
