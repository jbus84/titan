import os
import sys
import pandas as pd
import lightgbm as lgb
import joblib
from sklearn.metrics import roc_auc_score, accuracy_score
import json
from src.forge.train import TitanTrainer
import src.analysis.titan_config as cfg

class TitanValidator:
    """
    Validates a Candidate Model against the Production Model.
    """
    def __init__(self, data_dir="data/ml/features_ohlc", model_dir="models"):
        self.trainer = TitanTrainer(data_dir=data_dir)
        self.model_dir = model_dir
        self.candidate_dir = os.path.join(model_dir, "candidates")
        
    def validate(self, candidate_meta_path: str, oos_start_date: str = "2025-01-01") -> bool:
        """
        Compare Candidate vs Prod on data >= oos_start_date.
        """
        print(f"Validating Candidate: {candidate_meta_path}")
        with open(candidate_meta_path, 'r') as f:
            meta = json.load(f)
            
        # Load Models
        try:
            cand_buy = joblib.load(meta['buy_path'])
            cand_sell = joblib.load(meta['sell_path'])
            
            prod_buy_path = os.path.join(self.model_dir, "prod_buy.joblib")
            prod_sell_path = os.path.join(self.model_dir, "prod_sell.joblib")
            
            prod_buy = joblib.load(prod_buy_path)
            prod_sell = joblib.load(prod_sell_path)
            print("Production Models loaded.")
        except FileNotFoundError:
            print("No Production Model found. Auto-Promote Candidate.")
            return True
            
        # Load Validation Data
        full_df = self.trainer.load_data()
        val_df = full_df.filter(pd.to_datetime(full_df['timestamp']) >= pd.to_datetime(oos_start_date)).to_pandas()
        
        if len(val_df) < 100:
            print("Insufficient validation data!")
            return False
            
        valid_features = meta['features']
        X_val = val_df[valid_features].fillna(0)
        y_buy = (val_df['target_max_gain'] >= cfg.BUY_TARGET_BPS).astype(int)
        y_sell = (val_df['target_max_drop'] <= cfg.SELL_TARGET_BPS).astype(int)
        
        # Inference
        print(f"Evaluating on {len(X_val)} rows (Post-{oos_start_date})...")
        
        # Metrics: Precision at Threshold (The Titan Metric)
        threshold = cfg.BUY_PROB_THRESHOLD
        
        def get_titan_metrics(model, X, y, side_threshold):
            probs = model.predict_proba(X)[:, 1]
            # Titan Strategy: Signal if Prob > Threshold
            signals = probs >= side_threshold
            
            if signals.sum() == 0:
                print("  No signals generated!")
                return 0.0, 0
                
            # Precision (Win Rate)
            wins = y[signals].sum()
            total = signals.sum()
            win_rate = wins / total
            return win_rate, total

        print(f"Validating at Threshold {threshold}...")
        
        # BUY SIDE
        cand_wr_buy, cand_vol_buy = get_titan_metrics(cand_buy, X_val, y_buy, cfg.BUY_PROB_THRESHOLD)
        prod_wr_buy, prod_vol_buy = get_titan_metrics(prod_buy, X_val, y_buy, cfg.BUY_PROB_THRESHOLD)
        
        print(f"Buy Side: Cand WR={cand_wr_buy:.1%} ({cand_vol_buy} trades) vs Prod WR={prod_wr_buy:.1%} ({prod_vol_buy} trades)")
        
        # SELL SIDE
        cand_wr_sell, cand_vol_sell = get_titan_metrics(cand_sell, X_val, y_sell, cfg.SELL_PROB_THRESHOLD)
        prod_wr_sell, prod_vol_sell = get_titan_metrics(prod_sell, X_val, y_sell, cfg.SELL_PROB_THRESHOLD)
        
        print(f"Sell Side: Cand WR={cand_wr_sell:.1%} ({cand_vol_sell} trades) vs Prod WR={prod_wr_sell:.1%} ({prod_vol_sell} trades)")
        
        # GATING LOGIC (Titan Rules)
        # 1. win rate must not degrade significantly (allow 1% drop variance)
        # 2. volume must not collapse (allow 20% drop)
        
        # GATING LOGIC (Titan Rules)
        # 1. win rate must not degrade significantly (allow 1% drop variance)
        # 2. volume must not collapse (allow 20% drop)
        
        wr_tolerance = 0.01 
        vol_tolerance = 0.8
        
        processed_reasons = []
        
        # Check Buy
        buy_wr_pass = cand_wr_buy >= prod_wr_buy - wr_tolerance
        buy_vol_pass = cand_vol_buy >= prod_vol_buy * vol_tolerance
        
        # Check Sell
        sell_wr_pass = cand_wr_sell >= prod_wr_sell - wr_tolerance
        sell_vol_pass = cand_vol_sell >= prod_vol_sell * vol_tolerance
        
        # Special Logic: Upgrade from Zero
        if prod_vol_buy == 0 and cand_vol_buy > 0 and cand_wr_buy > 0.60: 
            buy_wr_pass = True
            buy_vol_pass = True
            processed_reasons.append("Buy Side: Zero-to-Hero Upgrade.")
            
        if prod_vol_sell == 0 and cand_vol_sell > 0 and cand_wr_sell > 0.60: 
            sell_wr_pass = True
            sell_vol_pass = True
            processed_reasons.append("Sell Side: Zero-to-Hero Upgrade.")
            
        # Collect Failures
        if not buy_wr_pass: processed_reasons.append(f"Buy WR degraded ({cand_wr_buy:.1%} < {prod_wr_buy:.1%})")
        if not buy_vol_pass: processed_reasons.append(f"Buy Volume collapsed ({cand_vol_buy} < {prod_vol_buy})")
        if not sell_wr_pass: processed_reasons.append(f"Sell WR degraded ({cand_wr_sell:.1%} < {prod_wr_sell:.1%})")
        if not sell_vol_pass: processed_reasons.append(f"Sell Volume collapsed ({cand_vol_sell} < {prod_vol_sell})")
        
        buy_pass = buy_wr_pass and buy_vol_pass
        sell_pass = sell_wr_pass and sell_vol_pass

        if buy_pass and sell_pass:
            msg = "VALIDATION PASSED (Titan Standards Met)."
            if processed_reasons: msg += " " + "; ".join(processed_reasons)
            print(msg)
            return True, msg
        else:
            msg = "VALIDATION FAILED: " + "; ".join(processed_reasons)
            print(msg)
            return False, msg

if __name__ == "__main__":
    # Test One
    pass
