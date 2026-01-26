
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def analyze_profitability():
    print("=== 5 BPS High-Threshold (Th=0.60) Profitability Analysis ===")
    
    # Strategy Parameters
    TP_BPS = 5.0
    SL_BPS = 5.0
    COMMISSION_BPS = 0.5 
    
    # Prototype Performance (High Velocity @ Th=0.60 -> 68.3% WR, ~2900 trades)
    WIN_RATE = 0.683
    TRADES_PER_YEAR = 5800 # 8777 trades in 1.5 years -> ~5800/yr
    
    # Scenarios: Spread Impact (in BPS/Pips)
    spreads = [0.0, 0.2, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0]
    
    results = []
    
    print(f"\nMetric Assumptions:")
    print(f"  Target: {TP_BPS} BPS")
    print(f"  Stop:   {SL_BPS} BPS")
    print(f"  Comm:   {COMMISSION_BPS} BPS")
    print(f"  Model WR: {WIN_RATE:.1%}")
    print("-" * 60)
    print(f"{'Spread':<8} | {'Cost':<6} | {'Net Win':<8} | {'Net Loss':<8} | {'Exp (BPS)':<10} | {'Breakeven WR':<12}")
    print("-" * 60)
    
    for spread in spreads:
        # Cost Analysis
        # Limit Orders: Might pay spread on stop, earn on limit? 
        # Conservative (Market-like): Pay spread on Entry, Exit is Passive?
        # Let's assume Worst Case (Market Entry/Exit) vs Best Case (Limit Entry/Exit)
        
        # Scenario A: "Aggressive" Limit Orders (Pay 0 spread, but maybe miss fills?)
        # Let's model "Average Slippage/Friction" as the Spread
        
        total_cost = COMMISSION_BPS + spread
        
        net_win = TP_BPS - total_cost
        net_loss = SL_BPS + total_cost
        
        # Expectancy
        ev = (WIN_RATE * net_win) - ((1 - WIN_RATE) * net_loss)
        
        # Breakeven Win Rate
        # WR * Win - (1-WR) * Loss = 0
        # WR(Win + Loss) = Loss
        # WR = Loss / (Win + Loss)
        # Note: Win/Loss here are Gross Terms for the formula or Net?
        # Net Win = Gross_TP - Cost
        # Total Risk = Gross_SL + Cost
        # WR * (Gross_TP - Cost) - (1-WR) * (Gross_SL + Cost) = 0
        # WR * Gross_TP - WR*Cost - Gross_SL - Cost + WR*Gross_SL + WR*Cost = 0
        # WR (Gross_TP + Gross_SL) = Gross_SL + Cost
        # WR = (Gross_SL + Cost) / (Gross_TP + Gross_SL)
        
        be_wr = (SL_BPS + total_cost) / (TP_BPS + SL_BPS + 0) # Costs usually cancel out in ratio? No.
        # Let's derive simpler:
        # PnL = WR*(TP - Cost) - (1-WR)*(SL + Cost) = 0
        # WR*TP - WR*Cost - SL - Cost + WR*SL + WR*Cost = 0
        # WR*(TP+SL) = SL + Cost
        # WR = (SL + Cost) / (TP + SL)
        
        # Wait, if I pay spread on both sides? Usually Spread is paid once (entry or exit depending).
        # Assuming Spread is total round trip friction.
        
        be_win_rate = (SL_BPS + total_cost) / (TP_BPS + SL_BPS)
        
        results.append({
            "Spread": spread,
            "Expectancy": ev,
            "BE_WR": be_win_rate
        })
        
        print(f"{spread:<8.1f} | {total_cost:<6.1f} | {net_win:<8.1f} | {net_loss:<8.1f} | {ev:<10.2f} | {be_win_rate:.1%}")

    print("-" * 60)
    print("\nCONCLUSION:")
    
    # Identify maximum viable spread
    viable_spreads = [r for r in results if r["Expectancy"] > 0]
    if viable_spreads:
        max_spread = viable_spreads[-1]["Spread"]
        print(f"Strategy is profitable up to Spread = {max_spread} BPS.")
    else:
        print("Strategy is NOT profitable at 0 spread (impossible given stats).")

if __name__ == "__main__":
    analyze_profitability()
