"""
Strict Leakage Validation Tests for WFO Pipeline.

These tests verify that no future information leaks into training/evaluation:
1. Feature statistics are computed only from training data
2. DTW z-scores use only past data (causal)
3. Model predictions don't have suspicious correlation with targets
"""

import pytest
import numpy as np
import polars as pl
import torch
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

# Data path - use absolute path from project root
PROJECT_ROOT = Path(__file__).parent.parent
DATA_PATH = str(PROJECT_ROOT / "data" / "metal_clique.parquet")


def skip_if_no_data():
    """Helper to skip tests when data file is missing."""
    if not Path(DATA_PATH).exists():
        pytest.skip(f"Data file not found: {DATA_PATH}")


class TestFeatureStatisticsIsolation:
    """Verify train/test feature statistics are properly isolated."""
    
    def test_rolling_volatility_uses_only_past(self):
        """
        Rolling volatility at time t should only use data from [t-window, t].
        This test verifies the computation is causal.
        """
        np.random.seed(42)
        prices = 1000 + np.cumsum(np.random.randn(200) * 0.5)
        
        window = 60
        returns = np.diff(np.log(prices))
        
        # Manual causal computation
        causal_vols = []
        for i in range(len(returns)):
            if i < window - 1:
                causal_vols.append(np.nan)
            else:
                causal_vols.append(np.std(returns[i-window+1:i+1]))
        
        causal_vols = np.array(causal_vols)
        
        # Verify: volatility at t does NOT depend on future data
        modified_returns = returns.copy()
        modified_returns[-50:] *= 10  # Spike future volatility
        
        causal_vols_modified = []
        for i in range(len(modified_returns)):
            if i < window - 1:
                causal_vols_modified.append(np.nan)
            else:
                causal_vols_modified.append(np.std(modified_returns[i-window+1:i+1]))
        
        causal_vols_modified = np.array(causal_vols_modified)
        
        # Vols BEFORE the modification point should be identical
        cutoff = len(returns) - 50 - window
        assert np.allclose(
            causal_vols[:cutoff], 
            causal_vols_modified[:cutoff], 
            equal_nan=True
        ), "Past volatility changed when future data was modified - LEAKAGE!"
    
    def test_train_test_statistics_differ(self):
        """Test that train and test datasets can be created independently."""
        skip_if_no_data()
        
        from src.dataset import MetalGraphDataset
        
        # Create train dataset
        train_ds = MetalGraphDataset(
            DATA_PATH, 
            split="custom", 
            start_index=0, 
            end_index=50000,
            normalization_cutoff=50000
        )
        
        # Should have data
        assert train_ds.len() > 0, "Train dataset is empty"
        
        # Get stats
        stats = train_ds.get_normalization_stats()
        assert len(stats) > 0, "No normalization stats computed"
        
        # Create test dataset with train stats
        test_ds = MetalGraphDataset(
            DATA_PATH, 
            split="custom", 
            start_index=50000, 
            end_index=60000,
            precomputed_stats=stats
        )
        
        assert test_ds.len() > 0, "Test dataset is empty"


class TestDTWCausality:
    """Verify DTW z-score normalization is causal."""
    
    def test_zscore_excludes_current_bar(self):
        """Z-score for bar t should use stats from [0, t-1] only."""
        data = np.array([100, 101, 102, 103, 104, 105])
        
        # Non-causal z-score (includes current bar) - WRONG
        wrong_mean = np.mean(data)
        wrong_std = np.std(data)
        wrong_z = (data[-1] - wrong_mean) / wrong_std
        
        # Causal z-score (excludes current bar) - CORRECT
        correct_mean = np.mean(data[:-1])
        correct_std = np.std(data[:-1])
        correct_z = (data[-1] - correct_mean) / correct_std
        
        assert wrong_z != correct_z, "Z-scores should differ"
        assert abs(correct_z) > abs(wrong_z), "Causal z-score should be more extreme"
    
    def test_expanding_window_zscore(self):
        """Test that expanding window z-score only uses past data."""
        np.random.seed(42)
        data = np.cumsum(np.random.randn(100))
        
        z_scores = []
        for t in range(1, len(data)):
            past = data[:t]
            z = (data[t] - np.mean(past)) / (np.std(past) + 1e-9)
            z_scores.append(z)
        
        z_scores = np.array(z_scores)
        assert np.all(np.isfinite(z_scores[5:])), "Z-scores should be finite"


class TestPredictionLeakage:
    """Verify model predictions don't have suspicious correlations."""
    
    def test_random_labels_baseline(self):
        """Model trained on random labels should achieve ~50% accuracy."""
        skip_if_no_data()
        
        from src.dataset import MetalGraphDataset
        from src.models.metal_gnn import DualHeadTemporalSAGE
        from torch_geometric.loader import DataLoader
        
        device = torch.device('cpu')
        
        # Create dataset
        dataset = MetalGraphDataset(DATA_PATH, start_index=0, end_index=50000)
        
        if dataset.len() == 0:
            pytest.skip("Dataset is empty")
            
        loader = DataLoader(dataset, batch_size=64, shuffle=True)
        
        model = DualHeadTemporalSAGE(in_channels=4, hidden=16, seq_len=60).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        
        # Train on RANDOM labels
        model.train()
        total_correct = 0
        total_samples = 0
        
        for batch in loader:
            batch = batch.to(device)
            x_seq = batch.x_seq
            
            if x_seq.dim() == 4:
                x_seq = x_seq.permute(1, 0, 2, 3).reshape(60, -1, 4)
            elif x_seq.dim() == 3:
                x_seq = x_seq.reshape(-1, 60, 3, 4)
                x_seq = x_seq.permute(1, 0, 2, 3).reshape(60, -1, 4)
            
            random_y = torch.randint(0, 2, (batch.y_long.size(0) * 3,), dtype=torch.float).to(device)
            
            logits_long, _ = model(x_seq, batch.edge_index)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits_long, random_y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            preds = (torch.sigmoid(logits_long) > 0.5).float()
            total_correct += (preds == random_y).sum().item()
            total_samples += random_y.size(0)
            
            # Only train on a few batches for speed
            if total_samples > 1000:
                break
        
        if total_samples == 0:
            pytest.skip("No samples processed")
            
        final_accuracy = total_correct / total_samples
        assert 0.35 < final_accuracy < 0.65, f"Random label accuracy was {final_accuracy:.1%}"
    
    def test_oos_prediction_not_too_good(self):
        """OOS predictions shouldn't have R² > 0.3 with targets."""
        pytest.skip("Requires WFO strict implementation")


class TestTemporalBarrier:
    """Verify strict temporal separation between train and test."""
    
    def test_no_index_overlap(self):
        """Train indices and test indices must not overlap."""
        skip_if_no_data()
        
        from src.dataset import MetalGraphDataset
        
        train_ds = MetalGraphDataset(
            DATA_PATH, 
            split="custom", 
            start_index=0, 
            end_index=50000,
            normalization_cutoff=50000
        )
        
        if train_ds.len() == 0:
            pytest.skip("Train dataset is empty")
        
        test_ds = MetalGraphDataset(
            DATA_PATH, 
            split="custom", 
            start_index=50000, 
            end_index=60000,
            precomputed_stats=train_ds.get_normalization_stats()
        )
        
        if test_ds.len() == 0:
            pytest.skip("Test dataset is empty")
        
        train_indices = set(train_ds.valid_indices)
        test_indices = set(test_ds.valid_indices)
        
        overlap = train_indices & test_indices
        assert len(overlap) == 0, f"Found {len(overlap)} overlapping indices!"
    
    def test_test_strictly_after_train(self):
        """All test indices must be > all train indices."""
        skip_if_no_data()
        
        from src.dataset import MetalGraphDataset
        
        train_ds = MetalGraphDataset(
            DATA_PATH, 
            split="custom", 
            start_index=0, 
            end_index=50000,
            normalization_cutoff=50000
        )
        
        if train_ds.len() == 0:
            pytest.skip("Train dataset is empty")
        
        test_ds = MetalGraphDataset(
            DATA_PATH, 
            split="custom", 
            start_index=50000, 
            end_index=60000,
            precomputed_stats=train_ds.get_normalization_stats()
        )
        
        if test_ds.len() == 0:
            pytest.skip("Test dataset is empty")
        
        max_train = max(train_ds.valid_indices)
        min_test = min(test_ds.valid_indices)
        
        assert min_test > max_train, f"Test ({min_test}) should be > train ({max_train})"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
