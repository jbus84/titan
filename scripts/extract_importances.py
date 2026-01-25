
import os
import sys
import joblib
import pandas as pd

# Add project root
sys.path.append(os.getcwd())
try:
    import src.core.titan_config as cfg
except ImportError:
    print("Run from root")
    sys.exit(1)

def extract_importances():
    print("=== MODEL FEATURE IMPORTANCE AUDIT ===")
    
    model_names = ['vel_10', 'vel_5', 'rev_5']
    
    all_importances = {}
    
    for name in model_names:
        m_path = os.path.join("models/production_cascade", f"{name}.joblib")
        if not os.path.exists(m_path):
            print(f"Model {name} not found.")
            continue
            
        model = joblib.load(m_path)
        
        # LightGBM importance
        importances = model.feature_importances_
        feature_names = model.feature_name_
        
        df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        print(f"\nTop 20 Features for {name}:")
        print(df.head(20).to_markdown(index=False))
        
        all_importances[name] = df.head(20)

    # Save to CSV for the report
    for name, df in all_importances.items():
        df.to_csv(f"models/{name}_top_features.csv", index=False)

if __name__ == "__main__":
    extract_importances()
