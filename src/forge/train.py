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
from sklearn.preprocessing import StandardScaler

# Config Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import src.core.titan_config as cfg
import src.core.ftmo_config as ftmo_cfg
from src.strategy.news_filter import NewsFilter

class TitanTrainer:
    """
    Automates the training of Titan Strategy models.
    """
    def __init__(self, data_dir: str = "data/ml/features_ohlc_realistic", model_dir: str = "models/candidates"):
        self.data_dir = data_dir
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)
        
        self.feature_cols = [
            'vol_1h', 'vol_4h', 'vol_24h', 
            'roc_1h', 'roc_4h', 
            'rsi_14', 'dist_sma50', 'dist_sma200',
            'rv_15m', 'range_1h', 'atr_14',
            'log_ret', 
            'cum_log_ret_reset', 'dir_cum_sum_reset',
            # REMOVED (Leakage Phase 58): 'avg_dur_5bps', 'avg_dur_3bps',
            # Phase 35: Advanced Features
            'vol_acceleration', 'vol_term_structure',
            'efficiency_ratio_2h', 'wick_skew',
            'close_pos_15m', 'log_ret_norm', 'roc_1h_norm',
            'day_of_week', 'hour_of_day', 'rsi_7',
            'vwap_dist_norm', 'persistence_8', 'persistence_16',
            # Phase 35: Wave 2 Features
            # Phase 76: Macro Features (Daily/Weekly Context)
            'rsi_1d', 'atr_1d', 'dist_sma50_1d', 'dist_weekly_1d',
            # Phase 85: Smart Features (Restored)
            'vol_ratio_1d', 'efficiency_1d', 'wick_skew_1d', 'close_pos_1d',
            'vol_slope_1h', 'range_compression_ratio', 'efficiency_ratio_30m',
            'bars_since_high_2h', 'bars_since_low_2h', 'up_down_tick_ratio',
            'bars_since_spike'
        ]
        # Add 10 lags for key features
        for i in range(1, 11):
            self.feature_cols.extend([
                f'cum_log_ret_reset_lag{i}',
                f'dir_cum_sum_reset_lag{i}',
                f'rv_15m_lag{i}'
            ])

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
                # Enforce consistent Timezone (UTC)
                if df["timestamp"].dtype != pl.Datetime("ns", "UTC"):
                    # If timezone naive, assume UTC. If different TZ, convert.
                    if df["timestamp"].dtype == pl.Datetime("ns", None):
                        df = df.with_columns(pl.col("timestamp").dt.replace_time_zone("UTC"))
                    else:
                        df = df.with_columns(pl.col("timestamp").dt.convert_time_zone("UTC"))

                df = df.with_columns(pl.lit(pair_name).alias('pair'))
                all_dfs.append(df)
            except Exception as e:
                print(f"Error loading {pair_name}: {e}")
                
        if not all_dfs:
            raise ValueError("No data loaded")
            
        full_df = pl.concat(all_dfs, how='diagonal')
        
        # Filter for Live Trading Sessions Only
        full_df = self._filter_for_live_sessions(full_df)
        
        # Ensure Targets (Recompute to be safe)
        full_df = self._compute_targets(full_df)
        return full_df
    
    def _filter_for_live_sessions(self, df: pl.DataFrame) -> pl.DataFrame:
        """Filter out bars that wouldn't be traded live (weekends, news periods)."""
        print(f"Filtering training data for live sessions... (before: {len(df):,} rows)")
        
        # 1. Apply News Filter
        news_filter = NewsFilter()
        df = news_filter.apply_filter(df)
        df = df.filter(pl.col('news_restricted') == False)
        
        # 2. Remove weekends (Friday 21:00 UTC to Sunday 21:00 UTC)
        # In Polars: weekday() returns 1-7 (Mon=1, Sun=7)
        df = df.with_columns([
            pl.col('timestamp').dt.weekday().alias('_weekday'),
            pl.col('timestamp').dt.hour().alias('_hour')
        ])
        
        # Remove Saturday (6) and Sunday (7)
        # Also remove Friday after 21:00 UTC
        df = df.filter(
            ~(
                (pl.col('_weekday') == 6) |  # Saturday
                (pl.col('_weekday') == 7) |  # Sunday
                ((pl.col('_weekday') == 5) & (pl.col('_hour') >= 21))  # Friday after 21:00
            )
        )
        
        # Cleanup temp columns
        df = df.drop(['_weekday', '_hour'])
        
        print(f"After filtering: {len(df):,} rows")
        return df

    def _compute_targets(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Recompute targets using Triple Barrier Method (Path Dependency).
        Checks for pre-computed parquet cache first.
        """
        cache_path = "data/processed/triple_barrier_labels.parquet"
        if os.path.exists(cache_path):
            print(f"Loading pre-computed labels from cache: {cache_path}")
            labels_df = pl.read_parquet(cache_path)
            # Filter labels to only include the timestamps we have in the main df
            # (handles cases where master_ohlc was re-filtered)
            df = df.join(labels_df, on=['pair', 'timestamp'], how='left')
            
            # Simple check if join worked (at least one label col should exist)
            label_cols = [c for c in df.columns if 'label' in c]
            if label_cols:
                return df
            print("Cache join failed or columns missing. Falling back to re-computation...")

        print("Computing Path-Dependent Survival Labels (Triple Barrier)...")
        df = df.sort(['pair', 'timestamp'])
        
        # Parallel processing of pairs
        from joblib import Parallel, delayed
        
        def process_pair(pair_df):
            # Extract as numpy
            bid_high = pair_df['bid_high'].to_numpy()
            bid_low = pair_df['bid_low'].to_numpy()
            ask_high = pair_df['ask_high'].to_numpy()
            ask_low = pair_df['ask_low'].to_numpy()
            ask_close = pair_df['ask_close'].to_numpy()
            bid_close = pair_df['bid_close'].to_numpy()
            
            n = len(pair_df)
            # 3-class labels: 0=Stop Loss, 1=Take Profit, 2=Timeout
            # Asymmetric (10/40)
            buy_labels = np.full(n, 2.0)  # Default to Timeout
            sell_labels = np.full(n, 2.0)  # Default to Timeout
            # Symmetric (20/20)
            buy_labels_20 = np.full(n, 2.0)
            sell_labels_20 = np.full(n, 2.0)
            
            # Symmetric (10/10)
            buy_labels_10 = np.full(n, 2.0)
            sell_labels_10 = np.full(n, 2.0)
            
            # Symmetric (50/50)
            buy_labels_50 = np.full(n, 2.0)
            sell_labels_50 = np.full(n, 2.0)
            
            # Grid Search (30, 40, 60)
            buy_labels_30 = np.full(n, 2.0)
            sell_labels_30 = np.full(n, 2.0)
            buy_labels_40 = np.full(n, 2.0)
            sell_labels_40 = np.full(n, 2.0)
            buy_labels_60 = np.full(n, 2.0)
            sell_labels_60 = np.full(n, 2.0)
            buy_labels_100 = np.full(n, 2.0)
            sell_labels_100 = np.full(n, 2.0)
            buy_labels_5 = np.full(n, 2.0)
            sell_labels_5 = np.full(n, 2.0)
            
            # Constants
            horizon_5 = 8   # 5 bps
            horizon = 16    # 10, 20 bps
            horizon_30 = 24 # 30 bps
            horizon_40 = 32 # 40 bps
            horizon_50 = 48 # 50 bps
            horizon_60 = 64 # 60 bps
            horizon_100 = 160 # 100 bps (Structural Trends)
            
            tp_bps = 10.0
            sl_bps = 40.0
            sym_bps_10 = 10.0
            sym_bps_20 = 20.0
            sym_bps_30 = 30.0
            sym_bps_40 = 40.0
            sym_bps_50 = 50.0
            sym_bps_60 = 60.0
            sym_bps_100 = 100.0
            sym_bps_5 = 5.0
            
            max_h = max(horizon, horizon_30, horizon_40, horizon_50, horizon_60, horizon_100)
            
            for i in range(n - max_h):
                # BUY: Entry @ ask_close[i]
                entry_buy = ask_close[i]
                buy_hits_tp = -1
                buy_hits_sl = -1
                buy_hits_tp_20 = -1
                buy_hits_sl_20 = -1
                buy_hits_tp_10 = -1
                buy_hits_sl_10 = -1
                buy_hits_tp_50 = -1
                buy_hits_sl_50 = -1
                buy_hits_tp_30 = -1
                buy_hits_sl_30 = -1
                buy_hits_tp_40 = -1
                buy_hits_sl_40 = -1
                buy_hits_tp_60 = -1
                buy_hits_sl_60 = -1
                buy_hits_tp_100 = -1
                buy_hits_sl_100 = -1
                buy_hits_tp_5 = -1
                buy_hits_sl_5 = -1
                
                # SELL: Entry @ bid_close[i]
                entry_sell = bid_close[i]
                sell_hits_tp = -1
                sell_hits_sl = -1
                sell_hits_tp_20 = -1
                sell_hits_sl_20 = -1
                sell_hits_tp_10 = -1
                sell_hits_sl_10 = -1
                sell_hits_tp_50 = -1
                sell_hits_sl_50 = -1
                sell_hits_tp_30 = -1
                sell_hits_sl_30 = -1
                sell_hits_tp_40 = -1
                sell_hits_sl_40 = -1
                sell_hits_tp_60 = -1
                sell_hits_sl_60 = -1
                sell_hits_tp_100 = -1
                sell_hits_sl_100 = -1
                sell_hits_tp_5 = -1
                sell_hits_sl_5 = -1

                # Scan window
                for s in range(1, max_h + 1):
                    # For shallow targets (horizon 16 and below)
                    if s <= horizon:
                        # 5 bps
                        if s <= horizon_5:
                            if buy_hits_tp_5 == -1 and buy_hits_sl_5 == -1:
                                if bid_high[i+s] >= entry_buy * (1 + sym_bps_5/10000): buy_hits_tp_5 = s
                                elif bid_low[i+s] <= entry_buy * (1 - sym_bps_5/10000): buy_hits_sl_5 = s
                            if sell_hits_tp_5 == -1 and sell_hits_sl_5 == -1:
                                if ask_low[i+s] <= entry_sell * (1 - sym_bps_5/10000): sell_hits_tp_5 = s
                                elif ask_high[i+s] >= entry_sell * (1 + sym_bps_5/10000): sell_hits_sl_5 = s

                        # Buy Path (Asymmetric 10/40)
                        if buy_hits_tp == -1 and buy_hits_sl == -1:
                            if bid_high[i+s] >= entry_buy * (1 + tp_bps/10000):
                                buy_hits_tp = s
                            elif bid_low[i+s] <= entry_buy * (1 - sl_bps/10000):
                                buy_hits_sl = s
                        
                        # Buy Path (Symmetric 20/20)
                        if buy_hits_tp_20 == -1 and buy_hits_sl_20 == -1:
                            if bid_high[i+s] >= entry_buy * (1 + sym_bps_20/10000):
                                buy_hits_tp_20 = s
                            elif bid_low[i+s] <= entry_buy * (1 - sym_bps_20/10000):
                                buy_hits_sl_20 = s

                        # Buy Path (Symmetric 10/10)
                        if buy_hits_tp_10 == -1 and buy_hits_sl_10 == -1:
                            if bid_high[i+s] >= entry_buy * (1 + sym_bps_10/10000):
                                buy_hits_tp_10 = s
                            elif bid_low[i+s] <= entry_buy * (1 - sym_bps_10/10000):
                                buy_hits_sl_10 = s
                        
                        # Sell Path (Asymmetric 10/40)
                        if sell_hits_tp == -1 and sell_hits_sl == -1:
                            if ask_low[i+s] <= entry_sell * (1 - tp_bps/10000):
                                sell_hits_tp = s
                            elif ask_high[i+s] >= entry_sell * (1 + sl_bps/10000):
                                sell_hits_sl = s
                                
                        # Sell Path (Symmetric 20/20)
                        if sell_hits_tp_20 == -1 and sell_hits_sl_20 == -1:
                            if ask_low[i+s] <= entry_sell * (1 - sym_bps_20/10000):
                                sell_hits_tp_20 = s
                            elif ask_high[i+s] >= entry_sell * (1 + sym_bps_20/10000):
                                sell_hits_sl_20 = s

                        # Sell Path (Symmetric 10/10)
                        if sell_hits_tp_10 == -1 and sell_hits_sl_10 == -1:
                            if ask_low[i+s] <= entry_sell * (1 - sym_bps_10/10000):
                                sell_hits_tp_10 = s
                            elif ask_high[i+s] >= entry_sell * (1 + sym_bps_10/10000):
                                sell_hits_sl_10 = s

                    # For 50 bps (horizon 48)
                    if s <= horizon_50:
                        # Buy Path (Symmetric 50/50)
                        if buy_hits_tp_50 == -1 and buy_hits_sl_50 == -1:
                            if bid_high[i+s] >= entry_buy * (1 + sym_bps_50/10000):
                                buy_hits_tp_50 = s
                            elif bid_low[i+s] <= entry_buy * (1 - sym_bps_50/10000):
                                buy_hits_sl_50 = s
                        
                        # Sell Path (Symmetric 50/50)
                        if sell_hits_tp_50 == -1 and sell_hits_sl_50 == -1:
                            if ask_low[i+s] <= entry_sell * (1 - sym_bps_50/10000):
                                sell_hits_tp_50 = s
                            elif ask_high[i+s] >= entry_sell * (1 + sym_bps_50/10000):
                                sell_hits_sl_50 = s

                    # For 30, 40, 60 bps
                    if s <= horizon_30:
                        if buy_hits_tp_30 == -1 and buy_hits_sl_30 == -1:
                            if bid_high[i+s] >= entry_buy * (1 + sym_bps_30/10000): buy_hits_tp_30 = s
                            elif bid_low[i+s] <= entry_buy * (1 - sym_bps_30/10000): buy_hits_sl_30 = s
                        if sell_hits_tp_30 == -1 and sell_hits_sl_30 == -1:
                            if ask_low[i+s] <= entry_sell * (1 - sym_bps_30/10000): sell_hits_tp_30 = s
                            elif ask_high[i+s] >= entry_sell * (1 + sym_bps_30/10000): sell_hits_sl_30 = s

                    if s <= horizon_40:
                        if buy_hits_tp_40 == -1 and buy_hits_sl_40 == -1:
                            if bid_high[i+s] >= entry_buy * (1 + sym_bps_40/10000): buy_hits_tp_40 = s
                            elif bid_low[i+s] <= entry_buy * (1 - sym_bps_40/10000): buy_hits_sl_40 = s
                        if sell_hits_tp_40 == -1 and sell_hits_sl_40 == -1:
                            if ask_low[i+s] <= entry_sell * (1 - sym_bps_40/10000): sell_hits_tp_40 = s
                            elif ask_high[i+s] >= entry_sell * (1 + sym_bps_40/10000): sell_hits_sl_40 = s

                    if s <= horizon_60:
                        if buy_hits_tp_60 == -1 and buy_hits_sl_60 == -1:
                            if bid_high[i+s] >= entry_buy * (1 + sym_bps_60/10000): buy_hits_tp_60 = s
                            elif bid_low[i+s] <= entry_buy * (1 - sym_bps_60/10000): buy_hits_sl_60 = s
                        if sell_hits_tp_60 == -1 and sell_hits_sl_60 == -1:
                            if ask_low[i+s] <= entry_sell * (1 - sym_bps_60/10000): sell_hits_tp_60 = s
                            elif ask_high[i+s] >= entry_sell * (1 + sym_bps_60/10000): sell_hits_sl_60 = s

                    if s <= horizon_100:
                        if buy_hits_tp_100 == -1 and buy_hits_sl_100 == -1:
                            if bid_high[i+s] >= entry_buy * (1 + sym_bps_100/10000): buy_hits_tp_100 = s
                            elif bid_low[i+s] <= entry_buy * (1 - sym_bps_100/10000): buy_hits_sl_100 = s
                        if sell_hits_tp_100 == -1 and sell_hits_sl_100 == -1:
                            if ask_low[i+s] <= entry_sell * (1 - sym_bps_100/10000): sell_hits_tp_100 = s
                            elif ask_high[i+s] >= entry_sell * (1 + sym_bps_100/10000): sell_hits_sl_100 = s
                            
                # 3-Class Labeling (Asymmetric)
                # BUY
                if buy_hits_tp != -1 and (buy_hits_sl == -1 or buy_hits_tp < buy_hits_sl):
                    buy_labels[i] = 1.0  # TP
                elif buy_hits_sl != -1:
                    buy_labels[i] = 0.0  # SL
                # SELL
                if sell_hits_tp != -1 and (sell_hits_sl == -1 or sell_hits_tp < sell_hits_sl):
                    sell_labels[i] = 1.0  # TP
                elif sell_hits_sl != -1:
                    sell_labels[i] = 0.0  # SL
                    
                # 3-Class Labeling (Symmetric 20/20)
                # BUY
                if buy_hits_tp_20 != -1 and (buy_hits_sl_20 == -1 or buy_hits_tp_20 < buy_hits_sl_20):
                    buy_labels_20[i] = 1.0  # TP
                elif buy_hits_sl_20 != -1:
                    buy_labels_20[i] = 0.0  # SL
                # SELL
                if sell_hits_tp_20 != -1 and (sell_hits_sl_20 == -1 or sell_hits_tp_20 < sell_hits_sl_20):
                    sell_labels_20[i] = 1.0  # TP
                elif sell_hits_sl_20 != -1:
                    sell_labels_20[i] = 0.0  # SL

                # 3-Class Labeling (Symmetric 10/10)
                # BUY
                if buy_hits_tp_10 != -1 and (buy_hits_sl_10 == -1 or buy_hits_tp_10 < buy_hits_sl_10):
                    buy_labels_10[i] = 1.0  # TP
                elif buy_hits_sl_10 != -1:
                    buy_labels_10[i] = 0.0  # SL
                # SELL
                if sell_hits_tp_10 != -1 and (sell_hits_sl_10 == -1 or sell_hits_tp_10 < sell_hits_sl_10):
                    sell_labels_10[i] = 1.0  # TP
                elif sell_hits_sl_10 != -1:
                    sell_labels_10[i] = 0.0  # SL
                
                # 3-Class Labeling (Symmetric 50/50)
                # BUY
                if buy_hits_tp_50 != -1 and (buy_hits_sl_50 == -1 or buy_hits_tp_50 < buy_hits_sl_50):
                    buy_labels_50[i] = 1.0  # TP
                elif buy_hits_sl_50 != -1:
                    buy_labels_50[i] = 0.0  # SL
                # SELL
                if sell_hits_tp_50 != -1 and (sell_hits_sl_50 == -1 or sell_hits_tp_50 < sell_hits_sl_50):
                    sell_labels_50[i] = 1.0  # TP
                elif sell_hits_sl_50 != -1:
                    sell_labels_50[i] = 0.0  # SL

                # Grid Search (30, 40, 60)
                if buy_hits_tp_30 != -1 and (buy_hits_sl_30 == -1 or buy_hits_tp_30 < buy_hits_sl_30): buy_labels_30[i] = 1.0
                elif buy_hits_sl_30 != -1: buy_labels_30[i] = 0.0
                if sell_hits_tp_30 != -1 and (sell_hits_sl_30 == -1 or sell_hits_tp_30 < sell_hits_sl_30): sell_labels_30[i] = 1.0
                elif sell_hits_sl_30 != -1: sell_labels_30[i] = 0.0

                if buy_hits_tp_40 != -1 and (buy_hits_sl_40 == -1 or buy_hits_tp_40 < buy_hits_sl_40): buy_labels_40[i] = 1.0
                elif buy_hits_sl_40 != -1: buy_labels_40[i] = 0.0
                if sell_hits_tp_40 != -1 and (sell_hits_sl_40 == -1 or sell_hits_tp_40 < sell_hits_sl_40): sell_labels_40[i] = 1.0
                elif sell_hits_sl_40 != -1: sell_labels_40[i] = 0.0

                if buy_hits_tp_60 != -1 and (buy_hits_sl_60 == -1 or buy_hits_tp_60 < buy_hits_sl_60): buy_labels_60[i] = 1.0
                elif buy_hits_sl_60 != -1: buy_labels_60[i] = 0.0
                if sell_hits_tp_60 != -1 and (sell_hits_sl_60 == -1 or sell_hits_tp_60 < sell_hits_sl_60): sell_labels_60[i] = 1.0
                elif sell_hits_sl_60 != -1: sell_labels_60[i] = 0.0

                if buy_hits_tp_100 != -1 and (buy_hits_sl_100 == -1 or buy_hits_tp_100 < buy_hits_sl_100): buy_labels_100[i] = 1.0
                elif buy_hits_sl_100 != -1: buy_labels_100[i] = 0.0
                if sell_hits_tp_100 != -1 and (sell_hits_sl_100 == -1 or sell_hits_tp_100 < sell_hits_sl_100): sell_labels_100[i] = 1.0
                elif sell_hits_sl_100 != -1: sell_labels_100[i] = 0.0

                if buy_hits_tp_5 != -1 and (buy_hits_sl_5 == -1 or buy_hits_tp_5 < buy_hits_sl_5): buy_labels_5[i] = 1.0
                elif buy_hits_sl_5 != -1: buy_labels_5[i] = 0.0
                if sell_hits_tp_5 != -1 and (sell_hits_sl_5 == -1 or sell_hits_tp_5 < sell_hits_sl_5): sell_labels_5[i] = 1.0
                elif sell_hits_sl_5 != -1: sell_labels_5[i] = 0.0
                    
            return pair_df.with_columns([
                pl.Series('buy_label', buy_labels),
                pl.Series('sell_label', sell_labels),
                pl.Series('buy_label_20', buy_labels_20),
                pl.Series('sell_label_20', sell_labels_20),
                pl.Series('buy_label_10', buy_labels_10),
                pl.Series('sell_label_10', sell_labels_10),
                pl.Series('sell_label_50', sell_labels_50),
                pl.Series('buy_label_30', buy_labels_30),
                pl.Series('sell_label_30', sell_labels_30),
                pl.Series('buy_label_40', buy_labels_40),
                pl.Series('sell_label_40', sell_labels_40),
                pl.Series('buy_label_60', buy_labels_60),
                pl.Series('sell_label_60', sell_labels_60),
                pl.Series('buy_label_100', buy_labels_100),
                pl.Series('sell_label_100', sell_labels_100),
                pl.Series('buy_label_5', buy_labels_5),
                pl.Series('sell_label_5', sell_labels_5)
            ])

        # Group by pair and process
        pair_groups = [group for name, group in df.group_by('pair')]
        results = Parallel(n_jobs=-1)(delayed(process_pair)(g) for g in pair_groups)
        
        final_df = pl.concat(results)
        
        # Add legacy targets for info
        final_df = final_df.with_columns([
            ((pl.col('bid_high').rolling_max(window_size=16).shift(-16).over('pair') - pl.col('ask_close')) / pl.col('ask_close') * 10000).alias('target_max_gain'),
            ((pl.col('ask_low').rolling_min(window_size=16).shift(-16).over('pair') - pl.col('bid_close')) / pl.col('bid_close') * 10000).alias('target_max_drop')
        ])
        
        return final_df.filter(pl.col('buy_label').is_not_null())

    def train_candidate(self, dataset_end_date: datetime = None, prob_threshold: float = 0.65, buy_params: dict = None, sell_params: dict = None, target_suffix: str = "", model_type: str = "lightgbm", class_weight: dict = None) -> dict:
        """
        Train a new candidate model.
        target_suffix: "" for 10/40 asymmetric, "_20" for 20/ symmetric.
        model_type: "lightgbm" or "catboost"
        class_weight: dict or "balanced" (for LightGBM sk-learn API)
        """
        run_id = str(uuid.uuid4())[:8]
        print(f"Starting Training Run: {run_id} ({model_type})")
        
        # Resolve Params
        if model_type == 'catboost':
            # Default CatBoost Params if none provided
            default_cb = {
                'iterations': 1000, 
                'learning_rate': 0.05, 
                'depth': 6, 
                'loss_function': 'MultiClass',
                'verbose': False,
                'allow_writing_files': False
            }
            final_buy_params = default_cb.copy()
            final_sell_params = default_cb.copy()
        else:
            final_buy_params = cfg.LGB_PARAMS_BUY.copy()
            final_sell_params = cfg.LGB_PARAMS_SELL.copy()

        if buy_params:
            final_buy_params.update(buy_params)
            
        if sell_params:
            final_sell_params.update(sell_params)
        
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
        # Use target_suffix to select the appropriate label columns
        prefix_buy = f'buy_label{target_suffix}'
        prefix_sell = f'sell_label{target_suffix}'
        
        # Use raw 3-class labels: 0=SL, 1=TP, 2=Timeout
        y_buy = pdf_train[prefix_buy].astype(int)
        y_sell = pdf_train[prefix_sell].astype(int)
        
        # Print label distribution for insight
        print(f"Training on Target: {prefix_buy}")
        print(f"BUY Label Distribution: TP(1)={ (y_buy==1).sum():,} | SL(0)={ (y_buy==0).sum():,} | Timeout(2)={ (y_buy==2).sum():,} ")
        print(f"SELL Label Distribution: TP(1)={ (y_sell==1).sum():,} | SL(0)={ (y_sell==0).sum():,} | Timeout(2)={ (y_sell==2).sum():,} ")
        
        # Standardize Features (CatBoost can handle raw, but let's consistency-check or stick to one pipeline)
        # Titan typically scales. Let's scale for now to keep mrm parity check simple (unless specifically skipped)
        print(f"Standardizing {len(available_feats)} features...")
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_train_df = pd.DataFrame(X_train_scaled, columns=available_feats, index=X_train.index)
        
        # Train
        print(f"Training on {len(X_train)} rows using {len(available_feats)} features...")
        
        if model_type == 'catboost':
            from catboost import CatBoostClassifier
            buy_model = CatBoostClassifier(**final_buy_params)
            sell_model = CatBoostClassifier(**final_sell_params)
        else:
            # class_weight is already in final_buy_params from config if set there
            # But the method arg overrides it if provided. 
            # We should reconcile.
            
            p_buy = final_buy_params.copy()
            p_sell = final_sell_params.copy()
            
            if class_weight is not None:
                p_buy['class_weight'] = class_weight
                p_sell['class_weight'] = class_weight
                
            buy_model = lgb.LGBMClassifier(**p_buy)
            sell_model = lgb.LGBMClassifier(**p_sell)

        buy_model.fit(X_train_df, y_buy)
        sell_model.fit(X_train_df, y_sell)
        
        # Save
        run_dir = os.path.join(self.model_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)
        
        buy_path = os.path.join(run_dir, "buy.joblib")
        sell_path = os.path.join(run_dir, "sell.joblib")
        scaler_path = os.path.join(run_dir, "scaler.joblib")
        
        joblib.dump(buy_model, buy_path)
        joblib.dump(sell_model, sell_path)
        joblib.dump(self.scaler, scaler_path)
        
        # Metadata
        # Resolve TP/SL from suffix (e.g. _5 or _25_10)
        clean_sfx = target_suffix.lstrip('_')
        parts = clean_sfx.split('_')
        if len(parts) == 2:
            buy_tp = float(parts[0])
            sell_tp = float(parts[0])
            sl_val = float(parts[1])
        else:
            try:
                buy_tp = float(parts[0]) if parts[0] else 10.0
            except:
                buy_tp = 10.0
            sell_tp = buy_tp
            sl_val = buy_tp if buy_tp > 5.0 else 100.0

        meta = {
            "run_id": run_id,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "train_start": str(pdf_train['timestamp'].min()),
            "train_end": str(pdf_train['timestamp'].max()),
            "features": available_feats,
            "buy_params": final_buy_params,
            "sell_params": final_sell_params,
            "buy_path": buy_path,
            "sell_path": sell_path,
            "buy_tp_bps": buy_tp,
            "sell_tp_bps": sell_tp,
            "sl_bps": sl_val,
            "timeout_hours": 8.0 if buy_tp >= 25.0 else (4.0 if buy_tp >= 20.0 else 2.0),
            "target_suffix": target_suffix,
            "model_type": model_type
        }
        
        with open(os.path.join(run_dir, f"meta.json"), 'w') as f:
            json.dump(meta, f, indent=2)
            
        # Also copy to root models/ as the "new candidates"
        joblib.dump(buy_model, os.path.join(self.model_dir, f"candidate_{run_id}_buy.joblib"))
        joblib.dump(sell_model, os.path.join(self.model_dir, f"candidate_{run_id}_sell.joblib"))
        joblib.dump(self.scaler, os.path.join(self.model_dir, f"candidate_{run_id}_scaler.joblib"))
        with open(os.path.join(self.model_dir, f"candidate_{run_id}_meta.json"), 'w') as f:
            json.dump(meta, f, indent=2)
        
        print(f"Training Complete. Candidates saved to {self.model_dir}")
        return meta

if __name__ == "__main__":
    trainer = TitanTrainer()
    trainer.train_candidate()
