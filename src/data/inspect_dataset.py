from src.data.dataset_10min import GraphDataset10Min
import torch
import numpy as np

def inspect():
    ds = GraphDataset10Min('data/graph_dataset_10min.parquet', seq_len=10)
    print(f"Dataset Len: {len(ds)}")
    
    # Check stats of node features
    feats = ds.node_features
    print("\nFeature Stats (Global):")
    print(f"Mean: {np.nanmean(feats, axis=(0,1))}")
    print(f"Std:  {np.nanstd(feats, axis=(0,1))}")
    print(f"Min:  {np.nanmin(feats, axis=(0,1))}")
    print(f"Max:  {np.nanmax(feats, axis=(0,1))}")
    
    # Check for NaNs
    if np.isnan(feats).any():
        print("WARNING: NaNs found in features!")
        
    # Check sample
    x, y = ds[0]
    print(f"\nSample 0:")
    print(f"X Shape: {x.shape}") # [10, 5, 4]
    print(f"Y: {y}")
    print("X[0] (First Step):")
    print(x[0])

if __name__ == "__main__":
    inspect()
