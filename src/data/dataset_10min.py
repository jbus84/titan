import torch
from torch.utils.data import Dataset
import polars as pl
import numpy as np

class GraphDataset10Min(Dataset):
    def __init__(self, parquet_path, seq_len=10, mode='train', split_idx=None):
        """
        mode: 'train', 'val', 'test'
        split_idx: (start_row, end_row) tuple for splitting
        """
        self.seq_len = seq_len
        
        # Load Data
        df = pl.read_parquet(parquet_path)
        
        # Select Features and Normalize
        # Nodes: GC, XAU, EUR, JPY, VOL
        # Features per node: [Close, High, Low, Returns, Vol] (keeping it simple 5-dim)
        # Actually, let's just use log-returns and generalized features to keep dims consistent.
        
        # Node 0: GC
        # Node 1: Spot (Target)
        # Node 2: EUR
        # Node 3: JPY
        # Node 4: Vol (Synthetic node or feature? Let's make it a node with its own state)
        
        # We need uniform features size per node.
        # Let's use: [LogRet_1m, LogRet_5m, LogRet_10m, Vol_60m, Spread]
        # For Vol node, returns might be change in vol.
        # Let's standardize: [LogRet, High-Low Range, Volatility, Spread]
        
        # Pre-calculate features strictly
        print(f"Preparing {mode} dataset...")
        
        # Filter by split if provided
        if split_idx:
            df = df.slice(split_idx[0], split_idx[1] - split_idx[0])
            
        self.timestamps = df['timestamp'].to_numpy()
        self.labels = df['label'].to_numpy() # Classes -1, 0, 1
        # Remap -1 to 2 for CrossEntropyLoss (0, 1, 2)
        # 0->0(Hold), 1->1(Buy), -1->2(Sell)
        self.labels_mapped = np.where(self.labels == -1, 2, self.labels)
        
        # Construct Node Features Matrix: [T, Nodes, Feats]
        # We have to build this carefully from columns
        
        # Helper to get features
        # Normalize: Robust scaler (median/IQR) or Z-score? Z-score is fine.
        # Note: In real life, fit scaler on TRAIN only. For now doing global z-score for speed/prototype.
        # Ideally should load scaler stats.
        
        # Let's just take Log Returns for now as primary feature
        # Calculate Log Returns if not present or ensure they are
        
        # Define Features per Node
        # 0: GC
        feat_gc = self._extract_node_feats(df, 'gc')
        # 1: XAU
        feat_xau = self._extract_node_feats(df, 'xau')
        # 2: EUR
        feat_eur = self._extract_node_feats(df, 'eur')
        # 3: JPY
        feat_jpy = self._extract_node_feats(df, 'jpy')
        
        # 4: Vol State (Special)
        # Use XAU Vol as the features for this 'regime' node
        vol_val = df['vol_60m'].to_numpy().reshape(-1, 1)
        feat_vol = np.tile(vol_val, (1, 4)) # Repeat to match shape [T, 4] or pad
        
        # Stack Nodes: [T, 5, Feats]
        # Features used: [LogReturn, H-L Range, Spread, Vol] - Dim 4
        self.node_features = np.stack([feat_gc, feat_xau, feat_eur, feat_jpy, feat_vol], axis=1)
        
        # Normalize (Simple Global Z-Score for prototype)
        mean = np.nanmean(self.node_features, axis=(0,1))
        std = np.nanstd(self.node_features, axis=(0,1)) + 1e-6
        self.node_features = (self.node_features - mean) / std
        self.node_features = np.nan_to_num(self.node_features).astype(np.float32)
        
        # Define Static Edge Index (Adjacency)
        # 0:GC, 1:Spot, 2:EUR, 3:JPY, 4:Vol
        # Edges: 2->1, 3->1, 0->1, 4->1, 2->3, 3->2
        sources = [0, 2, 3, 4, 2, 3]
        targets = [1, 1, 1, 1, 3, 2] # EUR<->JPY interaction
        self.edge_index = torch.tensor([sources, targets], dtype=torch.long)
        
    def _extract_node_feats(self, df, prefix):
        # Features: Ret, Range, Spread (if avail else 0), Vol (xau vol context)
        # 1. Return
        close = df[f'{prefix}_close']
        ret = close.pct_change().fill_null(0).to_numpy()
        
        # 2. Range (High - Low) / Open
        # Handle case where high/low might not exist for all (e.g. synthetic vol node)
        try:
            high = df[f'{prefix}_high']
            low = df[f'{prefix}_low']
            rng = ((high - low) / close).fill_null(0).to_numpy()
        except:
            rng = np.zeros_like(ret)

        # 3. Spread (if matches pattern)
        try:
            spread = df[f'{prefix}_spread'].fill_null(0).to_numpy()
        except:
            spread = np.zeros_like(ret)
            
        # 4. Vol Context (Global XAU Vol) - Shared context for all nodes
        vol = df['vol_60m'].to_numpy()
        
        return np.stack([ret, rng, spread, vol], axis=1)

    def __len__(self):
        return len(self.labels) - self.seq_len

    def __getitem__(self, idx):
        # Sequence: [idx, idx+seq_len]
        # Target Label: at idx + seq_len - 1 (The label for the LAST step in sequence)
        
        # If we are predicting at time T (step 10 in seq), we use X[T-9...T].
        # Label is y[T], which is the 'future' return from T forward.
        
        start = idx
        end = idx + self.seq_len
        
        x = self.node_features[start:end] # [Seq, Nodes, Feats]
        y = self.labels_mapped[end-1]     # Label for decision at 'end' time
        
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)
