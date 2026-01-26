
import polars as pl

def verify_rolling():
    print("=== POLARS ROLLING VERIFICATION ===")
    
    # Create simple sequence
    df = pl.DataFrame({
        "idx": [0, 1, 2, 3, 4, 5],
        "val": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    })
    
    # Check rolling_mean(3)
    # Default behavior?
    df = df.with_columns([
        pl.col("val").rolling_mean(window_size=3).alias("roll_mean_3")
    ])
    
    print(df)
    
    # Expected at idx 2: (0+1+2)/3 = 1.0
    val_at_2 = df.filter(pl.col("idx") == 2)["roll_mean_3"][0]
    
    print(f"\nValue at index 2 (Window=3): {val_at_2}")
    
    if val_at_2 == 1.0:
        print("RESULT: ALIGNMENT IS BACKWARD/RIGHT-ALIGNED (SAFE).")
        print("At index i, it includes [i-2, i-1, i].")
    else:
        print(f"RESULT: ALIGNMENT IS SUSPICIOUS. Value: {val_at_2}")

if __name__ == "__main__":
    verify_rolling()
