from src.forge.train import TitanTrainer
from src.forge.validate import TitanValidator
from src.forge.promote import TitanPromoter
from src.forge.mrm import MRMReporter
from src.strategy.news_filter import NewsFilter
import polars as pl
import joblib
import pandas as pd
import json
import os
import src.analysis.titan_config as cfg

def run_forge_pipeline(force_promote=False, params=None):
    """
    Executes the full Titan Forge lifecycle:
    1. Train Candidate
    2. Validate Candidate
    3. Generate MRM Report
    4. Promote to Production (if valid)
    """
    print("=== TITAN FORGE START ===")
    
    # 1. Train
    trainer = TitanTrainer()
    # CRITICAL: Prevent leakage by training ONLY on history (Pre-2025)
    meta = trainer.train_candidate(dataset_end_date="2025-01-01", params=params)
    run_id = meta['run_id']
    meta_path = os.path.join(trainer.model_dir, f"candidate_{run_id}_meta.json")
    
    # 2. Validate
    validator = TitanValidator()
    # OOS date: ideally dynamic (e.g. last 30 days). For now fixed or relative.
    is_valid, validation_msg = validator.validate(meta_path, oos_start_date="2025-01-01")
    
    # 3. MRM Report
    print("Generating MRM Report...")
    reporter = MRMReporter()
    
    # Load Models & Data for Report
    cand_buy = joblib.load(meta['buy_path'])
    cand_sell = joblib.load(meta['sell_path'])
    
    prod_buy_path = os.path.join(validator.model_dir, "prod_buy.joblib")
    prod_buy = joblib.load(prod_buy_path) if os.path.exists(prod_buy_path) else None
    
    prod_sell_path = os.path.join(validator.model_dir, "prod_sell.joblib")
    prod_sell = joblib.load(prod_sell_path) if os.path.exists(prod_sell_path) else None
    
    # Load Data and Apply News Filter
    full_df = validator.trainer.load_data()
    print("Applying News Filter...")
    news_filter = NewsFilter()
    full_df = news_filter.apply_filter(full_df)
    
    # --- STRATEGY FILTERS (Match FTMO Baseline) ---
    # 1. Pair Exclusions
    excluded = cfg.EXCLUDED_PAIRS
    full_df = full_df.filter(~pl.col('pair').is_in(excluded))
    print(f"Excluded {len(excluded)} Toxic Pairs: {excluded}")
    
    # 2. News Filter (Strict: Drop, don't flag)
    # Count rows before
    count_before = full_df.height
    full_df = full_df.filter(pl.col('news_restricted') == False)
    count_after = full_df.height
    count_dropped = count_before - count_after
    print(f"News Filter Dropped {count_dropped} Data Points.")
    meta['news_dropped_points'] = count_dropped
    
    val_df = full_df.filter(pd.to_datetime(full_df['timestamp']) >= pd.to_datetime("2025-01-01")).to_pandas()
    X_val = val_df[meta['features']].fillna(0)
    
    # Targets (Replicated from train.py)
    y_buy = (val_df['target_max_gain'] >= cfg.BUY_TARGET_BPS).astype(int)
    y_sell = (val_df['target_max_drop'] <= cfg.SELL_TARGET_BPS).astype(int)
    
    # Pass Full DF (with news_restricted) to Reporter
    report_path = reporter.generate_report(
        cand_buy, cand_sell, 
        prod_buy, prod_sell, 
        X_val, y_buy, y_sell, 
        meta, is_valid, validation_msg=validation_msg, val_df=val_df
    )
    
    if is_valid or force_promote:
        if force_promote:
            print("Force Promote enabled. By-passing validation failure (if any).")
            
        # 4. Promote
        promoter = TitanPromoter()
        promoter.promote(meta_path)
        print("=== TITAN FORGE SUCCESS ===")
        return True, report_path
    else:
        print("=== TITAN FORGE HALTED (Validation Failed) ===")
        return False, report_path

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Force promotion skipping validation")
    parser.add_argument("--params", type=str, help="JSON string of parameter overrides")
    args = parser.parse_args()
    
    p_dict = json.loads(args.params) if args.params else None
    
    run_forge_pipeline(force_promote=args.force, params=p_dict)
