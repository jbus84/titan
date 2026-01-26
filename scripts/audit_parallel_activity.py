
import json
import pandas as pd
from datetime import datetime
import re

LOG_FILE = "uvicorn_final.log"

def audit_parallel_activity():
    print(f"Auditing {LOG_FILE} for Parallel Signals...")
    
    signals = []
    
    try:
        with open(LOG_FILE, 'r') as f:
            for line in f:
                if "model_inference" in line:
                    try:
                        # Extract JSON part (after timestamp/level if present)
                        # Assuming direct JSON or mixed
                        json_str = re.search(r'(\{.*\})', line)
                        if json_str:
                            data = json.loads(json_str.group(1))
                            if data.get("event") == "model_inference":
                                signals.append(data)
                    except:
                        continue
    except FileNotFoundError:
        print("Log file not found.")
        return

    if not signals:
        print("No inference logs found.")
        return
        
    df = pd.DataFrame(signals)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # 1. Check Probabilities High Enough
    print("\n--- PROBABILITY CHECK ---")
    print(df.groupby('model')['prob'].describe()[['min', 'max', 'mean']])
    
    # 2. Parallel Fire Check
    # Group by timestamp (rounded to second) and pair
    # If distinct models have prob > threshold in same second -> Parallel!
    
    fires = df[
        (df['prob'] > df['threshold']) & 
        (df['gate_open'] == True)
    ].copy()
    
    if fires.empty:
        print("\n❌ No signals fired (Prob < Threshold).")
        return

    print(f"\n✅ Found {len(fires)} raw firing signals.")
    
    # Check overlap
    fires['ts_sec'] = fires['timestamp'].dt.round('1s')
    counts = fires.groupby(['ts_sec', 'pair'])['model'].nunique()
    
    parallel = counts[counts > 1]
    
    print("\n--- PARALLELISM AUDIT ---")
    if not parallel.empty:
        print(f"✅ CONFIRMED: {len(parallel)} instances of multi-model firing!")
        print(parallel.head(5))
    else:
        print("⚠️ No parallel firing detected yet (Sequential only).")
        print("This is acceptable if trends were not strong enough to trigger >1 model.")

if __name__ == "__main__":
    audit_parallel_activity()
