import polars as pl
import numpy as np
import xgboost as xgb
from sklearn.metrics import classification_report, accuracy_score, cohen_kappa_score
from src.data.dataset_10min import GraphDataset10Min

def train_xgb():
    print("Loading Dataset via GraphDataset10Min to ensure identical features...")
    # We use the dataset class to get the exact same normalized features
    ds_train = GraphDataset10Min('data/graph_dataset_10min.parquet', seq_len=10, split_idx=(0, 250000))
    ds_val = GraphDataset10Min('data/graph_dataset_10min.parquet', seq_len=10, split_idx=(250000, 300000))
    ds_test = GraphDataset10Min('data/graph_dataset_10min.parquet', seq_len=10, split_idx=(300000, 355000))
    
    print("Flattening data for XGBoost...")
    # X shape: [N, Seq, Nodes, Feats] -> [N, Seq*Nodes*Feats]
    X_train = ds_train.node_features[:len(ds_train)].reshape(len(ds_train), -1)
    y_train = ds_train.labels_mapped[:len(ds_train)] # 0,1,2
    
    X_val = ds_val.node_features[:len(ds_val)].reshape(len(ds_val), -1)
    y_val = ds_val.labels_mapped[:len(ds_val)]
    
    X_test = ds_test.node_features[:len(ds_test)].reshape(len(ds_test), -1)
    y_test = ds_test.labels_mapped[:len(ds_test)]
    
    print(f"Train Shape: {X_train.shape}")
    print(f"Test Shape:  {X_test.shape}")
    
    # Train
    print("Training XGBoost...")
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        objective='multi:softprob',
        num_class=3,
        n_jobs=-1,
        eval_metric='mlogloss'
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=10
    )
    
    # Evaluate
    print("\n=== Validation Results ===")
    preds_val = model.predict(X_val)
    print(classification_report(y_val, preds_val, target_names=['Hold', 'Buy', 'Sell']))
    print(f"Kappa: {cohen_kappa_score(y_val, preds_val):.4f}")
    
    print("\n=== Test Results ===")
    preds_test = model.predict(X_test)
    probs_test = model.predict_proba(X_test)
    print(classification_report(y_test, preds_test, target_names=['Hold', 'Buy', 'Sell']))
    print(f"Kappa: {cohen_kappa_score(y_test, preds_test):.4f}")
    
    # Save Feature Importance
    imps = model.feature_importances_
    # Map back to features?
    # Shape [10, 5, 4] flattened: T0_N0_F0, T0_N0_F1...
    # Top 10 features?
    top_idx = np.argsort(imps)[::-1][:10]
    print("\nTop 10 Features (Indices):", top_idx)
    # Mapping logic:
    # Index = t * (5*4) + n * 4 + f
    # Nodes: 0:GC, 1:Spot, 2:EUR, 3:JPY, 4:Vol
    # Feats: 0:Ret, 1:Rng, 2:Spr, 3:Vol
    
    print("Interpretation:")
    nodes = ['GC', 'Spot', 'EUR', 'JPY', 'Vol']
    feats = ['Ret', 'Rng', 'Spr', 'VolCtx']
    for idx_val in top_idx:
        t = idx_val // 20
        rem = idx_val % 20
        n = rem // 4
        f = rem % 4
        print(f"Step {t} (Lag {9-t}), Node {nodes[n]}, Feat {feats[f]}: {imps[idx_val]:.4f}")

if __name__ == "__main__":
    train_xgb()
