import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import classification_report, accuracy_score

def predict_lag_direction(name, csv_path):
    print(f"\n=== Predicting Lag Direction for {name} ===")
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"File not found: {csv_path}")
        return

    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Target: 1 = Futures Lead (Lag > 0), 0 = Spot Lead (Lag < 0)
    # Drop rows where Lag is exactly 0 (rare)
    df = df[df['avg_lag'] != 0]
    df['target'] = (df['avg_lag'] > 0).astype(int)
    
    # Features
    df['hour'] = df['timestamp'].dt.hour
    df['dayofweek'] = df['timestamp'].dt.dayofweek
    
    # Lagged values (Prior Lag as feature)
    df['lag_t1'] = df['avg_lag'].shift(1)
    df['lag_t2'] = df['avg_lag'].shift(2)
    df['lag_t3'] = df['avg_lag'].shift(3)
    df['dist_t1'] = df['dtw_dist'].shift(1)
    
    df = df.dropna()
    
    features = ['hour', 'dayofweek', 'vol_f', 'vol_s', 'spread_mean', 
                'lag_t1', 'lag_t2', 'lag_t3', 'dist_t1']
    
    X = df[features]
    y = df['target']
    
    # Time-based split
    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    print(f"Base Rate (Futures Lead): {y_test.mean():.2%}")
    
    # Train XGBoost
    model = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, n_jobs=-1)
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    
    print(f"\nAccuracy: {acc:.2%}")
    print("\nClassification Report:")
    print(classification_report(y_test, preds, target_names=['Spot Leads', 'Futures Leads']))
    
    # Feature Importance
    imps = model.feature_importances_
    sorted_idx = np.argsort(imps)[::-1]
    print("\nTop Features:")
    for i in sorted_idx[:5]:
        print(f"  {features[i]}: {imps[i]:.4f}")

def main():
    predict_lag_direction("GOLD", "data/dtw_regime_scan.csv")
    predict_lag_direction("EUR", "data/dtw_scan_eur.csv")

if __name__ == "__main__":
    main()
