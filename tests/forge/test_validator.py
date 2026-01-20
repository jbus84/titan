import pytest
import pandas as pd
import numpy as np
import json
import os
from unittest.mock import MagicMock, patch
from src.forge.validate import TitanValidator
import src.core.titan_config as cfg

class MockModel:
    def __init__(self, prob_return):
        self.prob_return = prob_return
    def predict_proba(self, X):
        # Return probability for class 1
        # Shape (N, 2)
        N = len(X)
        probs = np.zeros((N, 2))
        probs[:, 1] = self.prob_return
        return probs

@pytest.fixture
def setup_env(tmp_path):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "candidates").mkdir()
    return model_dir

@patch('src.forge.validate.joblib.load')
@patch('src.forge.validate.TitanTrainer.load_data')
def test_validate_precision_logic(mock_load_data, mock_joblib, setup_env):
    """Verify validator respects Win Rate and Volume rules."""
    model_dir = setup_env
    validator = TitanValidator(model_dir=str(model_dir))
    
    # Mock Data to ensure Prod WR is not 100%
    # We want Prod to have 80% WR. So out of 10 trades, 8 wins, 2 losses.
    # We want Cand to have 80% WR. Out of 100 trades, 80 wins, 20 losses.
    
    targets = []
    # First 10 rows (Prod trades here): 8 wins, 2 losses
    targets.extend([cfg.BUY_TARGET_BPS + 1]*8 + [0]*2)
    # Remaining 90 rows (Cand trades here too): 72 wins, 18 losses -> 80% of 90 is 72.
    targets.extend([cfg.BUY_TARGET_BPS + 1]*72 + [0]*18)
    
    assert len(targets) == 100
    
    df = pd.DataFrame({
        'timestamp': pd.date_range('2025-02-01', periods=100),
        'vol_1h': [1]*100,
        'target_max_gain': targets,
        'target_max_drop': [0]*100
    })
    # Polars conversion for load_data
    import polars as pl
    mock_load_data.return_value = pl.from_pandas(df)
    
    # Create Meta
    meta = {"buy_path": "c_buy", "sell_path": "c_sell", "features": ["vol_1h"]}
    meta_path = model_dir / "meta.json"
    with open(meta_path, 'w') as f: json.dump(meta, f)
    
    # SCENARIO 1: Candidate Better
    # Prod: WR 50% (Probs=0.7 for 40 wins, 40 losses) -> Actually let's just force WR
    # Mock Models
    # Candidate: Predicts 0.9 (Trigger) on ALL rows.
    # Real Wins: 80. Total: 100. WR: 80%.
    cand_model = MockModel(0.9)
    
    # Prod: Predicts 0.9 on ALL rows.
    # But let's say logic... wait validator uses SAME data.
    # So if prob is constant, WR is constant.
    # To test logic, we need specific rows to have diff probs.
    # Let's make MockModel dynamic? Or simpler:
    # Use Mock objects for model that return specific array
    
    start_prob_high = np.array([0.9] * 100)
    
    cand_buy = MagicMock()
    cand_buy.predict_proba.return_value = np.column_stack((1-start_prob_high, start_prob_high))
    
    # Prod is slightly worse? 
    # Let's say Prod volume is lower.
    # Prod: Predicts 0.9 on first 10 rows (8 wins). WR 80%. Vol 10.
    # Cand: Predicts 0.9 on 100 rows (80 wins). WR 80%. Vol 100.
    # Should Pass (Volume increase, WR same).
    
    prod_probs = np.array([0.9]*10 + [0.1]*90)
    prod_buy = MagicMock()
    prod_buy.predict_proba.return_value = np.column_stack((1-prod_probs, prod_probs))
    
    # Same for Sell side (keep it simple, assume 0/0 or 100% to pass)
    # y_sell is all 0 (Losses).
    # If we predict 0 (No signal), volume 0.
    # Precision calc handles vol=0 -> returns 0.
    # Prod vol 0, Cand vol 0 -> Pass.
    
    cand_sell = MagicMock()
    cand_sell.predict_proba.return_value = np.array([[1, 0]]*100) # Prob 0
    prod_sell = MagicMock()
    prod_sell.predict_proba.return_value = np.array([[1, 0]]*100)
    
    # Mock loading
    def side_effect(path):
        if "prod" in str(path):
            if "buy" in str(path): return prod_buy
            return prod_sell
        else:
            if "buy" in str(path): return cand_buy
            return cand_sell
            
    mock_joblib.side_effect = side_effect
    
    # RUN
    # Prod WR=80% (8/10), Vol=10.
    # Cand WR=80% (80/100), Vol=100.
    # Pass.
    res, msg = validator.validate(str(meta_path))
    assert res == True
    
    # SCENARIO 2: Candidate Degradation
    # Cand predicts 0.9 on LAST 20 rows (which are Losses).
    # WR = 0%.
    # Prod WR = 80%.
    # Fail.
    cand_probs_fail = np.array([0.1]*80 + [0.9]*20)
    cand_buy.predict_proba.return_value = np.column_stack((1-cand_probs_fail, cand_probs_fail))
    
    res, msg = validator.validate(str(meta_path))
    assert res == False
