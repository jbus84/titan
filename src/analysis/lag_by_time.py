"""
Lead-Lag Analysis by Time-of-Day and Day-of-Week
Segments the return correlation to find session-specific patterns.
"""

import polars as pl
import numpy as np

def analyze_lag_by_time():
    print("=== LEAD-LAG ANALYSIS BY TIME ===")
    
    # Load aligned data
    aligned = pl.read_parquet("data/aligned_futures_spot.parquet")
    
    # Add time features
    aligned = aligned.with_columns([
        pl.col("timestamp").dt.hour().alias("hour"),
        pl.col("timestamp").dt.weekday().alias("weekday")  # 0=Monday, 6=Sunday
    ])
    
    # Drop nulls from returns
    aligned = aligned.drop_nulls(subset=["futures_ret", "spot_ret"])
    
    print(f"Total samples: {len(aligned)}")
    
    # === BY HOUR OF DAY ===
    print("\n=== CORRELATION BY HOUR OF DAY ===")
    print("Hour | Corr   | Samples | Interpretation")
    print("-" * 50)
    
    hour_results = []
    for hour in range(24):
        hour_data = aligned.filter(pl.col("hour") == hour)
        if len(hour_data) < 100:
            continue
        
        futures_ret = hour_data["futures_ret"].to_numpy()
        spot_ret = hour_data["spot_ret"].to_numpy()
        
        corr = np.corrcoef(futures_ret, spot_ret)[0, 1]
        
        # Check lag: correlate futures_ret[:-1] with spot_ret[1:]
        if len(futures_ret) > 2:
            lag1_corr = np.corrcoef(futures_ret[:-1], spot_ret[1:])[0, 1]
        else:
            lag1_corr = 0
            
        session = get_session(hour)
        hour_results.append({
            "hour": hour,
            "corr": corr,
            "lag1_corr": lag1_corr,
            "samples": len(hour_data),
            "session": session
        })
        
        # Interpretation
        if corr > 0.3:
            interp = "Strong sync"
        elif lag1_corr > corr and lag1_corr > 0.1:
            interp = "Futures LEADS"
        elif -lag1_corr > corr and -lag1_corr > 0.1:
            interp = "Spot LEADS"
        else:
            interp = "Weak/Noisy"
            
        print(f" {hour:02d}  | {corr:+.3f} | {len(hour_data):6d} | {session}: {interp}")
    
    # === BY DAY OF WEEK ===
    print("\n=== CORRELATION BY DAY OF WEEK ===")
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    print("Day | Corr   | Samples")
    print("-" * 30)
    
    for weekday in range(7):
        day_data = aligned.filter(pl.col("weekday") == weekday)
        if len(day_data) < 100:
            print(f"{days[weekday]} | N/A    | {len(day_data):6d}")
            continue
            
        futures_ret = day_data["futures_ret"].to_numpy()
        spot_ret = day_data["spot_ret"].to_numpy()
        corr = np.corrcoef(futures_ret, spot_ret)[0, 1]
        print(f"{days[weekday]} | {corr:+.3f} | {len(day_data):6d}")
    
    # === BEST HOURS ===
    print("\n=== TOP 5 HOURS BY CORRELATION ===")
    sorted_hours = sorted(hour_results, key=lambda x: x["corr"], reverse=True)
    for h in sorted_hours[:5]:
        print(f"  Hour {h['hour']:02d} ({h['session']}): {h['corr']:.3f}")
    
    # === LAG ANALYSIS: DOES FUTURES LEAD? ===
    print("\n=== LAG ANALYSIS: FUTURES[t] vs SPOT[t+1] ===")
    print("Hour | Lag0 Corr | Lag1 Corr | Futures Leads?")
    print("-" * 55)
    
    for h in hour_results:
        leads = "YES" if h["lag1_corr"] > h["corr"] and h["lag1_corr"] > 0.05 else "no"
        print(f" {h['hour']:02d}  | {h['corr']:+.4f}  | {h['lag1_corr']:+.4f}  | {leads}")

def get_session(hour):
    """Categorize hour into trading session (UTC)."""
    if 0 <= hour < 7:
        return "Asia"
    elif 7 <= hour < 12:
        return "London AM"
    elif 12 <= hour < 16:
        return "NY/London"
    elif 16 <= hour < 21:
        return "NY PM"
    else:
        return "Asia Open"

if __name__ == "__main__":
    analyze_lag_by_time()
