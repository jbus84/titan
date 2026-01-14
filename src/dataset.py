
import torch
import polars as pl
import numpy as np
from torch_geometric.data import Data, Dataset
from torch.utils.data import DataLoader


class MetalGraphDataset(Dataset):
    """
    Graph dataset for Metal Clique (Gold, Silver, Copper).
    
    LEAKAGE-SAFE DESIGN:
    - When normalization_cutoff is provided, rolling statistics are computed
      ONLY on data up to that cutoff index (train set boundary).
    - Test data uses the same statistics computed from train data only.
    """
    
    def __init__(
        self, 
        parquet_path, 
        seq_len=60, 
        prediction_horizon=12, 
        split="train", 
        start_index=None, 
        end_index=None,
        normalization_cutoff=None,
        precomputed_stats=None
    ):
        """
        Args:
            parquet_path: Path to aligned metal data.
            seq_len: Number of past time steps to include in one sample.
            prediction_horizon: Steps ahead to predict target.
            split: 'train' or 'test' (Legacy split).
            start_index: Optional custom start index (inclusive).
            end_index: Optional custom end index (exclusive).
            normalization_cutoff: Index up to which statistics should be computed.
                                  Use for test sets to prevent leakage.
            precomputed_stats: Dict of pre-computed normalization statistics.
                               If provided, uses these instead of computing.
        """
        super().__init__()
        self.seq_len = seq_len
        self.prediction_horizon = prediction_horizon
        self.normalization_cutoff = normalization_cutoff
        
        # Load Data
        df = pl.read_parquet(parquet_path)
        
        # Feature Engineering
        metals = ["gold", "silver", "copper"]
            
        # Sort chronologically
        df = df.sort("timestamp")
        
        # Filter out bad ticks (Zero or Negative prices)
        raw_len = len(df)
        for m in metals:
             df = df.filter(pl.col(f"{m}_close") > 0)
        
        # Calculate Log Returns (on valid prices only)
        for m in metals:
            df = df.with_columns(
                (pl.col(f"{m}_close").log().diff()).alias(f"{m}_ret")
            )
        
        # ========================================
        # LEAKAGE-SAFE VOLATILITY COMPUTATION
        # ========================================
        # Rolling volatility is computed causally (only past data).
        # If normalization_cutoff is specified, we compute stats only up to that point
        # and then apply them to the rest of the data.
        
        # Compute rolling volatility (this IS causal - only uses past 60 bars)
        for m in metals:
            df = df.with_columns(
                pl.col(f"{m}_ret").rolling_std(60).alias(f"{m}_vol")
            )
        
        # Time Signals (these are deterministic, no leakage risk)
        df = df.with_columns(
            (2 * np.pi * pl.col("timestamp").dt.hour() / 24).sin().alias("hour_sin"),
            (2 * np.pi * pl.col("timestamp").dt.hour() / 24).cos().alias("hour_cos")
        )
            
        # Drop Nulls FIRST (before computing stats)
        df = df.drop_nulls()
        
        # Explicitly remove Infs
        for m in metals:
             df = df.filter(~pl.col(f"{m}_ret").is_infinite())
             df = df.filter(~pl.col(f"{m}_ret").is_nan())
             df = df.filter(~pl.col(f"{m}_vol").is_nan())
             
        clean_len = len(df)
        print(f"Data Cleaning: {raw_len} -> {clean_len} (Dropped {raw_len - clean_len} bad/null samples)")
        
        # NOW compute normalization stats on CLEAN data
        if precomputed_stats is not None:
            # Use provided statistics (for test set)
            self._norm_stats = precomputed_stats
        else:
            # Store normalization statistics computed ONLY on training portion
            if normalization_cutoff is not None and raw_len > 0:
                # Adjust cutoff for cleaned data (rough approximation)
                cutoff_pct = normalization_cutoff / raw_len
                adjusted_cutoff = int(clean_len * cutoff_pct)
                train_df = df.head(adjusted_cutoff)
            else:
                train_df = df
                
            self._norm_stats = {}
            for m in metals:
                ret_col = train_df[f"{m}_ret"]
                vol_col = train_df[f"{m}_vol"]
                
                # Safe mean/std with fallback
                ret_mean = ret_col.mean()
                ret_std = ret_col.std()
                vol_mean = vol_col.mean()
                vol_std = vol_col.std()
                
                self._norm_stats[f"{m}_ret_mean"] = float(ret_mean) if ret_mean is not None else 0.0
                self._norm_stats[f"{m}_ret_std"] = (float(ret_std) if ret_std is not None else 1.0) + 1e-9
                self._norm_stats[f"{m}_vol_mean"] = float(vol_mean) if vol_mean is not None else 0.0
                self._norm_stats[f"{m}_vol_std"] = (float(vol_std) if vol_std is not None else 1.0) + 1e-9
        
        # Create Node Features (raw, unnormalized)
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

    def get_normalization_stats(self):
        """Return computed normalization statistics for use by test set."""
        return self._norm_stats.copy()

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
        
        return Data(x_seq=x_tensor, edge_index=self.edge_index, y_long=y_long_tensor, y_short=y_short_tensor, num_nodes=3)


if __name__ == "__main__":
    # Test Loading with leakage-safe mode
    print("=== Testing Leakage-Safe Dataset ===")
    
    # Train set: compute stats from first 80%
    train_ds = MetalGraphDataset(
        "data/metal_clique.parquet",
        start_index=0,
        end_index=50000,
        normalization_cutoff=50000  # Only use train data for stats
    )
    print(f"Train Dataset Length: {train_ds.len()}")
    
    # Get stats from train set
    train_stats = train_ds.get_normalization_stats()
    print(f"Train Stats Keys: {list(train_stats.keys())}")
    
    # Test set: use train stats
    test_ds = MetalGraphDataset(
        "data/metal_clique.parquet",
        start_index=50000,
        end_index=60000,
        precomputed_stats=train_stats
    )
    print(f"Test Dataset Length: {test_ds.len()}")
    
    sample = train_ds.get(0)
    print(f"Sample X Shape: {sample.x_seq.shape}")
    print(f"Sample Y Long: {sample.y_long}")
