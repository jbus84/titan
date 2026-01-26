
import polars as pl
from datetime import datetime, timezone
import sys
import os

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
except ImportError:
    print("Run from root")
    sys.exit(1)

def audit_targets():
    print("=== TARGET FEASIBILITY AUDIT (2023 vs 2025) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    periods = {
        '2023 (Train)': (datetime(2023, 1, 1, tzinfo=timezone.utc), datetime(2024, 1, 1, tzinfo=timezone.utc)),
        '2024 (OOS-1)': (datetime(2024, 1, 1, tzinfo=timezone.utc), datetime(2025, 1, 1, tzinfo=timezone.utc)),
        '2025 (OOS-2)': (datetime(2025, 1, 1, tzinfo=timezone.utc), datetime(2026, 1, 1, tzinfo=timezone.utc))
    }
    
    targets = [5, 10, 20, 25]
    
    # Define Regimes (from docs/REGIME_SPECIFICATION.md)
    # Using Polars expression syntax for efficiency
    regime_filters = {
        "ALL": pl.lit(True),
        "HighVelocity": (pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5),
        "MeanReversion": (pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5)),
        "SlowDiffusion": (pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9)),
        "StickyChop": (pl.col("avg_dur_5bps") > 7.0) | (pl.col("avg_dur_3bps") > 4.0)
    }

    pairs = df["pair"].unique().to_list()
    # If pair column missing, use placeholder
    if not pairs:
        pairs = ["ALL"]
        
    print(f"Pairs found: {len(pairs)} {pairs[:5]}...")

    results = []

    for label, (start, end) in periods.items():
        print(f"\nProcessing {label}...")
        period_df = df.filter((pl.col('timestamp') >= start) & (pl.col('timestamp') < end))
        
        if len(period_df) == 0:
            continue
            
        for pair in pairs:
            # Pair Filter
            p_df = period_df.filter(pl.col("pair") == pair) if pair != "ALL" else period_df
            
            if len(p_df) == 0: continue
            
            for regime_name, regime_expr in regime_filters.items():
                # Regime Filter
                r_df = p_df.filter(regime_expr)
                count = len(r_df)
                total_obs = len(p_df)
                if count < 50: continue # Skip tiny samples
                
                regime_share = count / total_obs
                
                for tgt in targets:
                    for side in ['buy', 'sell']:
                        col = f'{side}_label_{tgt}'
                        if col not in r_df.columns: continue
                        
                        # Calculate counts efficiently with Polars
                        # 1.0=WIN, 0.0=LOSS, 2.0=TIMEOUT
                        counts = r_df[col].value_counts()
                        
                        # Convert to dict for easy lookup
                        c_dict = {row[col]: row["count"] for row in counts.iter_rows(named=True)}
                        
                        n_win = c_dict.get(1.0, 0)
                        n_loss = c_dict.get(0.0, 0)
                        n_timeout = c_dict.get(2.0, 0)
                        total_valid = n_win + n_loss + n_timeout
                        
                        if total_valid == 0: continue
                        
                        base_win_rate = n_win / total_valid
                        
                        # Conditional Win Rate (excluding timeouts)
                        cond_denom = n_win + n_loss
                        cond_wr = n_win / cond_denom if cond_denom > 0 else 0.0
                        
                        results.append({
                            "Year": label.split()[0],
                            "Pair": pair,
                            "Regime": regime_name,
                            "Target": f"{tgt}bps",
                            "Side": side.upper(),
                            "Count": count,
                            "RegimeShare": regime_share,
                            "WinRate": base_win_rate,
                            "CondWR": cond_wr
                        })
    
    # Save to CSV
    os.makedirs("data/audit", exist_ok=True)
    out_file = "data/audit/feasibility_matrix.csv"
    res_df = pl.DataFrame(results)
    res_df.write_csv(out_file)
    print(f"\nDetailed Audit Saved to {out_file} ({len(res_df)} rows)")
    
    # Print Summary (Best Performer per Year)
    print("\n=== TOP 5 PERFORMING SEGMENTS (By Conditional WR) ===")
    top_performers = res_df.filter(pl.col("Count") > 1000).sort("CondWR", descending=True).head(10)
    print(top_performers)


if __name__ == "__main__":
    audit_targets()
