import polars as pl
import numpy as np
import xgboost as xgb
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score, precision_score

def train_enhanced_xgb():
    print("Loading Enhanced Dataset...")
    df = pl.read_parquet('data/enhanced_dataset.parquet')
    
    # Filter for High Confidence Samples
    print(f"Original Rows: {len(df)}")
    df = df.filter(pl.col('train_mask'))
    print(f"Filtered Rows (High Conf): {len(df)}")
    
    # Feature Construction (Lagging)
    # We need to create a flat feature vector for each row.
    # Features:
    # - Returns: gc, xau, eur, jpy (4)
    # - Pressure: gc, xau (2)
    # - Derived: basis_log, fx_impulse, vol_60m (3)
    # Total 9 base features per step.
    # Lags: 0 to 9 (10 steps) -> 90 features.
    
    # Helper to create lags efficiently in Polars
    # Note: Since we filtered rows, simple shifting breaks time continuity!
    # CRITICAL: We must create lag features BEFORE filtering.
    
    print("Oops, need to re-load and feature engineer BEFORE filtering...")
    # Reload full to lag properly
    df = pl.read_parquet('data/enhanced_dataset.parquet')
    
    # Define Base Features
    base_cols = [
        'gc_close', 'xau_close', 'eur_close', 'jpy_close', # For returns
        'gc_pressure', 'xau_pressure',
        'basis_log', 'fx_impulse', 'vol_60m'
    ]
    
    # Compute Returns in place if not strictly named
    # (assuming they exist or we calc)
    # Let's verify 'gc_close' exists.
    # Actually, let's just calc returns to be safe and consistent.
    for col in ['gc_close', 'xau_close', 'eur_close', 'jpy_close']:
        df = df.with_columns(pl.col(col).pct_change().fill_null(0).alias(f'{col}_ret'))
        
    feats = [
        'gc_close_ret', 'xau_close_ret', 'eur_close_ret', 'jpy_close_ret',
        'gc_pressure', 'xau_pressure',
        'basis_log', 'fx_impulse', 'vol_60m'
    ]
    
    # Create Lags 0..9
    # Polars `shift`
    lagged_cols = []
    for lag in range(10):
        for f in feats:
            new_name = f'{f}_lag{lag}'
            df = df.with_columns(pl.col(f).shift(lag).fill_null(0).alias(new_name))
            lagged_cols.append(new_name)
            
    # Now Filter for Training Mask
    df_train_set = df.filter(pl.col('train_mask'))
    
    # Train/Test Split (Time based)
    # 80/20 split of the filtered data
    n = len(df_train_set)
    train_size = int(n * 0.8)
    
    df_train = df_train_set.slice(0, train_size)
    df_test = df_train_set.slice(train_size, n - train_size)
    
    print(f"Train Size: {len(df_train)}")
    print(f"Test Size: {len(df_test)}")
    
    X_train = df_train.select(lagged_cols).to_numpy()
    y_train = df_train['binary_label'].to_numpy()
    
    X_test = df_test.select(lagged_cols).to_numpy()
    y_test = df_test['binary_label'].to_numpy()
    
    # XGBoost
    print("Training XGBoost (Binary)...")
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        eval_metric='logloss'
    )
    
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=20)
    
    # Eval
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)
    prec = precision_score(y_test, preds)
    
    print("\n=== Results (High Confidence) ===")
    print(f"Accuracy:  {acc:.2%}")
    print(f"ROC AUC:   {auc:.4f}")
    print(f"Precision: {prec:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, preds, target_names=['Down', 'Up']))
    
    # Feature Importance
    imps = model.feature_importances_
    sorted_idx = np.argsort(imps)[::-1][:10]
    print("\nTop 10 Features:")
    for i in sorted_idx:
        print(f"{lagged_cols[i]}: {imps[i]:.4f}")

if __name__ == "__main__":
    train_enhanced_xgb()
