
import polars as pl
import pandas as pd
import joblib
import numpy as np
import os
import sys
from datetime import datetime, timezone
import shutil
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

def load_twins(year):
    """Load the Twin Fleets for the specified year."""
    model_dir = f"models/twins/{year}"
    twins = {'trend': {}, 'reversion': {}}
    
    fleet_config = [
        ("EURGBP", 100), ("GBPUSD", 100), ("EURUSD", 100),
        ("USDJPY", 100), ("USDCAD", 100), ("USDCHF", 100),
    ]
    
    for regime in ['trend', 'reversion']:
        reg_dir = f"{model_dir}/{regime}"
        if not os.path.exists(reg_dir): continue
        
        for pair, N in fleet_config:
            buy_path = f"{reg_dir}/{pair.lower()}_st{N}_buy.joblib"
            sell_path = f"{reg_dir}/{pair.lower()}_st{N}_sell.joblib"
            
            if os.path.exists(buy_path) and os.path.exists(sell_path):
                twins[regime][pair] = {
                    'buy': joblib.load(buy_path),
                    'sell': joblib.load(sell_path)
                }
    return twins

def audit_twins_year(target_year, df, twins, th=0.60, target_floor=10.0):
    """Audit the Twin Fleets on the specific year with conviction and structural gating."""
    print(f"  Auditing {target_year} (Th={th}, Floor={target_floor}) with Vectorized Twin Fleets...")
    
    start_dt = datetime(target_year, 1, 1, tzinfo=timezone.utc)
    end_dt = datetime(target_year + 1, 1, 1, tzinfo=timezone.utc)
    
    audit_df = df.filter((pl.col("timestamp") >= start_dt) & (pl.col("timestamp") < end_dt))
    
    nf = NewsFilter()
    audit_df = nf.apply_filter(audit_df)
    audit_df = audit_df.filter(pl.col('news_restricted') == False)
    
    candidates = []
    pairs = list(twins['trend'].keys()) if twins['trend'] else list(twins['reversion'].keys())
    
    for pair in pairs:
        mask_pair = (audit_df['pair'] == pair)
        df_pair = audit_df.filter(mask_pair)
        if len(df_pair) == 0: continue
        
        # Split by Regime
        df_trend = df_pair.filter(pl.col("adx_1d") > 35).to_pandas()
        df_rev = df_pair.filter(pl.col("adx_1d") <= 35).to_pandas()
        
        for regime, pdf in [('trend', df_trend), ('reversion', df_rev)]:
            if len(pdf) == 0: continue
            if pair not in twins[regime]: continue
            
            model_pair = twins[regime][pair]
            feature_cols = model_pair['buy'].feature_name_
            X = pdf[feature_cols].fillna(0)
            
            # Batch Predict
            probs_buy = model_pair['buy'].predict_proba(X)
            probs_sell = model_pair['sell'].predict_proba(X)
            
            classes_b = model_pair['buy'].classes_
            classes_s = model_pair['sell'].classes_
            
            try:
                idx_1_b = np.where(classes_b == 1)[0][0]
                idx_0_b = np.where(classes_b == 0)[0][0]
                idx_1_s = np.where(classes_s == 1)[0][0]
                idx_0_s = np.where(classes_s == 0)[0][0]
            except IndexError:
                continue
                
            p1_buy_arr = probs_buy[:, idx_1_b]
            p0_sell_arr = probs_sell[:, idx_0_s]
            p1_sell_arr = probs_sell[:, idx_1_s]
            p0_buy_arr = probs_buy[:, idx_0_b]
            
            barrier_inf = 1000.0
            N = 100
            
            for i, row in enumerate(pdf.itertuples()):
                # Structural Filter: If target is too small, skip
                t_up = getattr(row, f"target_up_{N}")
                t_dn = getattr(row, f"target_dn_{N}")
                if (t_up < target_floor) or (t_dn < target_floor):
                    continue

                p1_b = p1_buy_arr[i]
                p0_s = p0_sell_arr[i]
                p1_s = p1_sell_arr[i]
                p0_b = p0_buy_arr[i]
                
                # Consensus: Buy Win + Sell Loss
                if (p1_b > th) and (p0_s > th):
                    candidates.append({
                        'pair': pair, 'time': row.timestamp, 'price': row.close,
                        'type': 'BUY', 'tp': barrier_inf, 'sl': barrier_inf,
                        'timeout_hours': N/4.0, 'yyyymm': row.timestamp.strftime('%Y%m')
                    })
                elif (p1_s > th) and (p0_b > th):
                    candidates.append({
                        'pair': pair, 'time': row.timestamp, 'price': row.close,
                        'type': 'SELL', 'tp': barrier_inf, 'sl': barrier_inf,
                        'timeout_hours': N/4.0, 'yyyymm': row.timestamp.strftime('%Y%m')
                    })
                
    if not candidates:
        print(f"  {target_year}: No signals.")
        return 0, 0, 0
        
    trades = precompute_trade_outcomes(candidates)
    if not trades:
        print(f"  {target_year}: No trades executed.")
        return 0, 0, 0
        
    net_bps = [t['gross_pnl_bps'] - 0.5 for t in trades]
    total_alpha = sum(net_bps)
    win_rate = (np.array(net_bps) > 0).mean()
    
    return len(trades), win_rate, total_alpha

def run_wfo_twins():
    print("=== TWIN FLEET WFO (Phase 86) ===")
    print("Architecture: Trend-Twin (ADX > 35) + Reversion-Twin (ADX <= 35)")
    print("Labels: N=100 Triple Barrier (Direct)")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Join Labels
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    # Audit for 2022 and 2025 (The Two Regimes)
    check_years = [2022, 2023, 2024, 2025]
    results = []
    
    print(f"\n{'Year':>6} | {'Count':>6} | {'WR':>8} | {'Alpha (BPS)':>12}")
    print("-" * 40)
    
    for year in check_years:
        twins = load_twins(2022) 
        count, wr, alpha = audit_twins_year(year, df, twins, th=0.58, target_floor=0.08)
        results.append((year, count, wr, alpha))
        print(f"{year:6d} | {count:6d} | {wr:8.2%} | {alpha:12.2f}")
        
    print("-" * 40)
    total_alpha = sum(r[3] for r in results)
    print(f"Total Twin Fleet Alpha: {total_alpha:,.2f} BPS")

if __name__ == "__main__":
    run_wfo_twins()
