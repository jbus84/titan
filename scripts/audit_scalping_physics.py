
import polars as pl
import pandas as pd
import numpy as np
import os
import sys

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
except ImportError:
    print("Run from root")
    sys.exit(1)

def audit_scalping_physics():
    print("=== SCALPING PHYSICS AUDIT: WHY WE CAN'T SCALP ===")
    
    # 1. THE MATH
    # We assume Market Orders (Retail).
    # Buying pays Ask (Price + Spread/2)
    # Selling pays Bid (Price - Spread/2)
    # Round Trip Cost = Spread.
    
    spreads = [0.5, 1.0, 1.2, 1.5, 2.0] # bps
    targets = [5, 10, 20, 50] # bps
    
    print("\n[PART 1: THEORETICAL BREAKEVEN]")
    print(f"{'Target':<10} {'Spread':<10} {'Eff. Reward':<12} {'Eff. Risk':<12} {'Req. WinRate':<15}")
    print("-" * 65)
    
    results = []
    
    for tgt in targets:
        for spr in spreads:
            # Assuming 1:1 Risk:Reward Ratio in raw terms (e.g. TP=5, SL=5)
            raw_reward = tgt
            raw_risk = tgt
            
            # Realized
            eff_reward = raw_reward - spr
            eff_risk = raw_risk + spr
            
            if eff_reward <= 0:
                req_wr = 1.0 # Impossible
            else:
                # EV = P(Win)*Eff_Reward - (1-P)*Eff_Risk = 0
                # P*Rew - Risk + P*Risk = 0
                # P*(Rew+Risk) = Risk
                # P = Risk / (Rew+Risk)
                req_wr = eff_risk / (eff_reward + eff_risk)
                
            results.append({
                "Target": tgt,
                "Spread": spr,
                "Eff_Reward": eff_reward,
                "Eff_Risk": eff_risk,
                "Req_WR": req_wr
            })
            
            # Filter for likely scenario (Spread=1.2 for GBPUSD, 1.0 for EURUSD)
            if spr == 1.2 and tgt in [5, 10, 20]:
                print(f"{tgt:<10} {spr:<10} {eff_reward:<12.1f} {eff_risk:<12.1f} {req_wr:<15.2%}")

    print("\n[PART 2: OBSERVED REALITY]")
    print("Checking actual base win rates in High Velocity regimes...")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Define Regime
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
    ])
    
    pairs = ["EURUSD", "GBPUSD"]
    
    for pair in pairs:
        print(f"\nPair: {pair} (High Velocity)")
        subset = df.filter((pl.col("pair") == pair) & (pl.col("is_HighVelocity") == True))
        
        for tgt in [5, 10, 20]:
            col_buy = f"buy_label_{tgt}"
            # Count
            # 1=Win, 0=Loss
            # Ignore Timeouts for "Active Win Rate"
            counts = subset[col_buy].value_counts()
            
            c_dict = {row[col_buy]: row["count"] for row in counts.iter_rows(named=True)}
            wins = c_dict.get(1.0, 0)
            losses = c_dict.get(0.0, 0)
            total = wins + losses
            
            if total == 0: continue
            
            actual_wr = wins / total
            
            # Find required WR for spread=1.0 (EUR) or 1.2 (GBP)
            spr = 1.0 if pair == "EURUSD" else 1.2
            req_row = next(r for r in results if r["Target"] == tgt and r["Spread"] == spr)
            req_wr = req_row["Req_WR"]
            
            diff = actual_wr - req_wr
            status = "PROFITABLE" if diff > 0 else "BURNING CASH"
            
            print(f"  Target {tgt}bps:")
            print(f"    Required WR (Spread {spr}): {req_wr:.2%}")
            print(f"    Actual WR (Raw Edge):     {actual_wr:.2%}")
            print(f"    Edge vs Spread:           {diff:+.2%} -> {status}")

if __name__ == "__main__":
    audit_scalping_physics()
