import pytest
import pandas as pd
import polars as pl
import numpy as np
import os
import shutil
import json
from unittest.mock import MagicMock, patch
from src.forge.train import TitanTrainer

@pytest.fixture
def temp_dirs(tmp_path):
    data_dir = tmp_path / "data"
    model_dir = tmp_path / "models"
    data_dir.mkdir()
    model_dir.mkdir()
    return data_dir, model_dir

def create_dummy_parquet(path):
    # create 100 rows of OHLC data
    dates = pd.date_range('2024-01-01', periods=100, freq='15T')
    df = pd.DataFrame({
        'timestamp': dates,
        'open': 1.0, 'high': 1.1, 'low': 0.9, 'close': 1.0, 'volume': 100,
        # Add dummy features
        'vol_1h': np.random.rand(100),
        'vol_4h': np.random.rand(100),
        'vol_24h': np.random.rand(100),
        'roc_1h': np.random.rand(100),
        'roc_4h': np.random.rand(100),
        'rsi_14': np.random.rand(100),
        'dist_sma50': np.random.rand(100),
        'dist_sma200': np.random.rand(100),
        'rv_15m': np.random.rand(100),
        'range_1h': np.random.rand(100),
        'atr_14': np.random.rand(100)
    })
    # Polars save
    pl.from_pandas(df).write_parquet(path)

def test_compute_targets_logic():
    """Verify 16-bar target calculation math."""
    trainer = TitanTrainer()
    
    # Create simple DF: Close=100. At T+16, High=110. Gain = 10%.
    # 16 bars later.
    # Row 0: Close=100. Row 16: High=110.
    # Target Gain for Row 0 should be (110-100)/100 * 10000 = 1000 BPS.
    
    data = {'timestamp': range(30), 'pair': ['A']*30, 'close': [100.0]*30, 'high': [100.0]*30, 'low': [100.0]*30}
    # Set future high
    data['high'][16] = 101.0 # 1% gain
    
    df = pl.DataFrame(data)
    
    res = trainer._compute_targets(df)
    
    # Row 0 should see the high at Row 16
    row0 = res.row(0, named=True)
    expected_gain = (101.0 - 100.0) / 100.0 * 10000 # 100 BPS
    
    assert row0['target_max_gain'] == expected_gain
    
    # Verify row near end is null (cannot see 16 bars ahead)
    # The function _compute_targets FILTERS nulls at the end
    # So length should be < 30
    assert len(res) <= (30 - 16)

@patch('src.forge.train.ftmo_cfg.SYMBOLS', {'TEST': 1})
def test_train_candidate_e2e(temp_dirs):
    data_dir, model_dir = temp_dirs
    
    # Setup Data
    create_dummy_parquet(data_dir / "TEST_ohlc.parquet")
    
    trainer = TitanTrainer(data_dir=str(data_dir), model_dir=str(model_dir))
    
    # Run Train
    meta = trainer.train_candidate()
    
    # Verify Artifacts
    assert "run_id" in meta
    assert os.path.exists(meta['buy_path'])
    assert os.path.exists(meta['sell_path'])
    
    json_path = model_dir / f"candidate_{meta['run_id']}_meta.json"
    assert json_path.exists()
