
import torch
import polars as pl
import numpy as np
from torch_geometric.data import Data, Dataset
from torch.utils.data import DataLoader

class MetalGraphDataset(Dataset):
    def __init__(self, parquet_path, seq_len=60, prediction_horizon=12, split="train", start_index=None, end_index=None):
        """
        Args:
            parquet_path: Path to aligned metal data.
            seq_len: Number of past time steps to include in one sample.
            prediction_horizon: Steps ahead to predict target.
            split: 'train' or 'test' (Legacy split).
            start_index: Optional custom start index (inclusive).
            end_index: Optional custom end index (exclusive).
        """
        super().__init__()
        self.seq_len = seq_len
        self.prediction_horizon = prediction_horizon
        
        # Load Data
        df = pl.read_parquet(parquet_path)
        
        # Feature Engineering
        # Calculate Log Returns
        metals = ["gold", "silver", "copper"]
            
        # Volatility (Rolling Std Dev of returns) - Window 60
        # Sort and Fill
        df = df.sort("timestamp")
        
        # ... prior code ...
        # Filter out bad ticks (Zero or Negative prices)
        raw_len = len(df)
        for m in metals:
             df = df.filter(pl.col(f"{m}_close") > 0)
        
        # Calculate Log Returns (on valid prices only)
        for m in metals:
            df = df.with_columns(
                (pl.col(f"{m}_close").log().diff()).alias(f"{m}_ret")
            )
            
        # Volatility
        for m in metals:
            df = df.with_columns(
                pl.col(f"{m}_ret").rolling_std(60).alias(f"{m}_vol")
            )
            
        # Time Signals
        df = df.with_columns(
            (2 * np.pi * pl.col("timestamp").dt.hour() / 24).sin().alias("hour_sin"),
            (2 * np.pi * pl.col("timestamp").dt.hour() / 24).cos().alias("hour_cos")
        )
            
        # Drop Nulls
        df = df.drop_nulls()
        
        # Explicitly remove Infs
        for m in metals:
             df = df.filter(~pl.col(f"{m}_ret").is_infinite())
             df = df.filter(~pl.col(f"{m}_ret").is_nan())
             df = df.filter(~pl.col(f"{m}_vol").is_nan())
             
        clean_len = len(df)
        print(f"Data Cleaning: {raw_len} -> {clean_len} (Dropped {raw_len - clean_len} bad/null samples)")
        
        # Create Node Features
        gold_feats = df.select(["gold_ret", "gold_vol", "hour_sin", "hour_cos"]).to_numpy()
        silver_feats = df.select(["silver_ret", "silver_vol", "hour_sin", "hour_cos"]).to_numpy()
        copper_feats = df.select(["copper_ret", "copper_vol", "hour_sin", "hour_cos"]).to_numpy()
        
        # Stack Nodes: [Time, Nodes, Feats]
        # Shape: [T, 3, 4]
        self.X = np.stack([gold_feats, silver_feats, copper_feats], axis=1)
        self.prices = df.select([f"{m}_close" for m in metals]).to_numpy()
        
        # Construct Graph Connectivity (Static Clique)
        source = [0, 0, 0, 1, 1, 1, 2, 2, 2]
        target = [0, 1, 2, 0, 1, 2, 0, 1, 2]
        self.edge_index = torch.tensor([source, target], dtype=torch.long)
        
        # Set Valid Indices
        max_valid_idx = len(self.X) - self.seq_len - self.prediction_horizon
        
        if start_index is not None and end_index is not None:
             # Custom Range (WFO)
             start = max(0, start_index)
             end = min(max_valid_idx, end_index)
             if start >= end:
                 self.valid_indices = range(0,0)
             else:
                 self.valid_indices = range(start, end)
        else:
            # Legacy Split
            split_idx = int(len(self.X) * 0.8)
            if split == "train":
                self.valid_indices = range(0, split_idx - self.seq_len - self.prediction_horizon)
            else:
                self.valid_indices = range(split_idx, max_valid_idx)

    def len(self):
        return len(self.valid_indices)

    def get(self, idx):
        # Allow indexing by logical index (0 to len) map to actual time index
        t = self.valid_indices[idx]
        
        # Input Sequence: t to t+seq_len
        x_window = self.X[t : t+self.seq_len] # [Seq, Nodes, Feats]
        
        # Target: Price change from (t+seq_len) to (t+seq_len+horizon)
        current_p = self.prices[t + self.seq_len - 1]
        future_p = self.prices[t + self.seq_len + self.prediction_horizon - 1]
        
        # Labels: return > 0?
        ret = (future_p - current_p) / current_p
        
        # Long Label: 1 if ret > 0.001 (threshold), else 0
        y_long = (ret > 0.001).astype(float)
        
        # Short Label: 1 if ret < -0.001, else 0
        y_short = (ret < -0.001).astype(float)
        
        # Tensor conversion
        x_tensor = torch.tensor(x_window, dtype=torch.float)
        y_long_tensor = torch.tensor(y_long, dtype=torch.float)
        y_short_tensor = torch.tensor(y_short, dtype=torch.float)
        
        # Return PyG Data object?
        # Actually, our model takes (x_seq, edge_index).
        # Standard PyG Data object usually stores x as [Nodes, Feats] (static).
        # Since we have temporal sequence on nodes, we pass it as a custom attribute or just 'x'.
        # Let's pass 'x' as [Seq, Nodes, Feats].
        
        return Data(x_seq=x_tensor, edge_index=self.edge_index, y_long=y_long_tensor, y_short=y_short_tensor, num_nodes=3)

if __name__ == "__main__":
    # Test Loading
    ds = MetalGraphDataset("data/metal_clique.parquet")
    print(f"Dataset Length: {ds.len()}")
    sample = ds.get(0)
    print(f"Sample X Shape: {sample.x_seq.shape}")
    print(f"Sample Y Long: {sample.y_long}")
    print(f"Edge Index: {sample.edge_index.shape}")
