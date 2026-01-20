import os
import sys
import glob
import pandas as pd
import polars as pl
import numpy as np
import lightgbm as lgb
import joblib
from datetime import datetime, timezone
import json
import uuid

# Config Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import src.analysis.titan_config as cfg
import src.core.ftmo_config as ftmo_cfg

class TitanTrainer:
    """
    Automates the training of Titan Strategy models.
    """
    def __init__(self, data_dir: str = "data/ml/features_ohlc", model_dir: str = "models/candidates"):
        self.data_dir = data_dir
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)
        
        self.feature_cols = [
            'vol_1h', 'vol_4h', 'vol_24h', 
            'roc_1h', 'roc_4h', 
            'rsi_14', 'dist_sma50', 'dist_sma200',
            'rv_15m', 'range_1h', 'atr_14'
        ]

    def load_data(self) -> pl.DataFrame:
        """Load and merge all pair data."""
        feature_files = glob.glob(os.path.join(self.data_dir, '*.parquet'))
        all_dfs = []
        
        for f in feature_files:
            pair_name = os.path.basename(f).replace('_ohlc.parquet', '')
            if pair_name not in ftmo_cfg.SYMBOLS:
                continue
            try:
                df = pl.read_parquet(f)
                df = df.with_columns(pl.lit(pair_name).alias('pair'))
                all_dfs.append(df)
            except Exception as e:
                print(f"Error loading {pair_name}: {e}")
                
        if not all_dfs:
            raise ValueError("No data loaded")
            
        full_df = pl.concat(all_dfs, how='diagonal')
        
        # Ensure Targets (Recompute to be safe)
        full_df = self._compute_targets(full_df)
        return full_df

    def _compute_targets(self, df: pl.DataFrame) -> pl.DataFrame:
        """Recompute 16-bar targets to ensure consistency."""
        df = df.sort(['pair', 'timestamp'])
        
        # 16-bar forward High/Low
        df = df.with_columns([
            pl.col('high').rolling_max(window_size=16).shift(-16).over('pair').alias('fwd_high_16'),
            pl.col('low').rolling_min(window_size=16).shift(-16).over('pair').alias('fwd_low_16')
        ])
        
        # Targets in BPS
        df = df.with_columns([
            ((pl.col('fwd_high_16') - pl.col('close')) / pl.col('close') * 10000).alias('target_max_gain'),
            ((pl.col('fwd_low_16') - pl.col('close')) / pl.col('close') * 10000).alias('target_max_drop')
        ])
        
        return df.filter(pl.col('target_max_gain').is_not_null())

    def train_candidate(self, dataset_end_date: datetime = None, params: dict = None) -> dict:
        """
        Train a new candidate model.
        params: Optional dictionary to override cfg.LGB_PARAMS.
        """
        run_id = str(uuid.uuid4())[:8]
        print(f"Starting Training Run: {run_id}")
        
        # Resolve Params
        final_params = cfg.LGB_PARAMS.copy()
        if params:
            print(f"Overriding parameters: {params}")
            final_params.update(params)
        
        full_df = self.load_data()
        
        if dataset_end_date:
            if isinstance(dataset_end_date, str):
                dataset_end_date = pd.to_datetime(dataset_end_date).tz_localize('UTC') if pd.to_datetime(dataset_end_date).tz is None else pd.to_datetime(dataset_end_date)
            # Polars needs standard datetime or compatible type
            full_df = full_df.filter(pl.col('timestamp') < dataset_end_date)
            
        pdf_train = full_df.to_pandas()
        
        # Robust Feature Selection
        available_feats = [f for f in self.feature_cols if f in pdf_train.columns]
        missing_feats = set(self.feature_cols) - set(available_feats)
        if missing_feats:
            print(f"Warning: Missing features in data: {missing_feats}")
            
        X_train = pdf_train[available_feats].fillna(0)
        y_buy = (pdf_train['target_max_gain'] >= cfg.BUY_TARGET_BPS).astype(int)
        y_sell = (pdf_train['target_max_drop'] <= cfg.SELL_TARGET_BPS).astype(int)
        
        # Train
        print(f"Training on {len(X_train)} rows using {len(available_feats)} features...")
        buy_model = lgb.LGBMClassifier(**final_params)
        buy_model.fit(X_train, y_buy)
        
        sell_model = lgb.LGBMClassifier(**final_params)
        sell_model.fit(X_train, y_sell)
        
        # Save
        buy_path = os.path.join(self.model_dir, f"candidate_{run_id}_buy.joblib")
        sell_path = os.path.join(self.model_dir, f"candidate_{run_id}_sell.joblib")
        
        joblib.dump(buy_model, buy_path)
        joblib.dump(sell_model, sell_path)
        
        # Metadata
        meta = {
            "run_id": run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "data_count": len(X_train),
            "train_start": str(pdf_train['timestamp'].min()),
            "train_end": str(pdf_train['timestamp'].max()),
            "features": available_feats,
            "params": final_params,
            "buy_path": buy_path,
            "sell_path": sell_path
        }
        
        with open(os.path.join(self.model_dir, f"candidate_{run_id}_meta.json"), 'w') as f:
            json.dump(meta, f, indent=2)
            
        print(f"Training Complete. Candidates saved to {self.model_dir}")
        return meta

if __name__ == "__main__":
    trainer = TitanTrainer()
    trainer.train_candidate()
