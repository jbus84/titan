
import os
import sys
import joblib
import pandas as pd
import polars as pl
import json

# Add project root to sys.path
sys.path.append(os.getcwd())

def audit_cascade_features():
    print("=== CASCADE MODEL FEATURE AUDIT ===")
    
    model_dir = "models/production_cascade"
    models = ["vel_20", "vel_10", "vel_5", "rev_5"]
    
    # Load Metadata to get feature names
    with open(f"{model_dir}/cascade_metadata.json", "r") as f:
        meta = json.load(f)
        
    # Assuming all models share the same feature set (which they should)
    # Use vel_5 features as reference
    feature_names = meta['vel_5']['features']
    
    importance_data = {'Feature': feature_names}
    
    for m_name in models:
        path = f"{model_dir}/{m_name}.joblib"
        if not os.path.exists(path):
            print(f"Warning: {path} not found.")
            continue
            
        print(f"Loading {m_name}...")
        clf = joblib.load(path)
        
        # Get Importance (Split and Gain)
        # Using Split is often more granular for "what is used often"
        # Using Gain is better for "what reduces error most"
        # Let's use Gain for "Impact"
        imp = clf.booster_.feature_importance(importance_type='gain')
        
        # Normalize to %
        total_gain = imp.sum()
        imp_pct = (imp / total_gain) * 100
        
        importance_data[m_name] = imp_pct
        
    df = pd.DataFrame(importance_data)
    
    # Calculate Average Importance to sort
    df['Avg_Imp'] = df[models].mean(axis=1)
    df = df.sort_values('Avg_Imp', ascending=False)
    
    # Display Top 20
    print("\n--- TOP 20 FEATURES ACROSS CASCADE ---")
    print(df.head(20).to_string(index=False, float_format="%.2f"))
    
    # Analyze Shifts
    # What matters for 20bps but NOT for 5bps?
    df['Swing_vs_Scalp'] = df['vel_20'] - df['vel_5']
    
    print("\n--- DISTINCTIVE FEATURES: SWING (Vel_20) vs SCALP (Vel_5) ---")
    print("Features favoring HUGE moves (Vel_20 > Vel_5):")
    print(df.sort_values('Swing_vs_Scalp', ascending=False).head(5)[['Feature', 'vel_20', 'vel_5', 'Swing_vs_Scalp']].to_string(index=False, float_format="%.2f"))
    
    print("\nFeatures favoring NOISE/SCALP (Vel_5 > Vel_20):")
    print(df.sort_values('Swing_vs_Scalp', ascending=True).head(5)[['Feature', 'vel_20', 'vel_5', 'Swing_vs_Scalp']].to_string(index=False, float_format="%.2f"))
    
    # Save
    df.to_csv(f"{model_dir}/cascade_feature_importance.csv", index=False)
    print(f"\nFull Compare saved to {model_dir}/cascade_feature_importance.csv")

if __name__ == "__main__":
    audit_cascade_features()
