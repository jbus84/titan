import pandas as pd
import numpy as np
import lightgbm as lgb
import os
import json
from datetime import datetime

class MRMReporter:
    """
    Generates Model Risk Management reports for Titan Models.
    Focus: Stability, Performance, Parameter Sensitivity.
    """
    def __init__(self, report_dir="models/reports"):
        self.report_dir = report_dir
        os.makedirs(self.report_dir, exist_ok=True)
        
    def generate_report(self, cand_model, prod_model, X_val, y_val, meta, validation_passed, val_df=None):
        run_id = meta['run_id']
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # 1. Performance Metrics (Naked)
        cand_probs = cand_model.predict_proba(X_val)[:, 1]
        prod_probs = prod_model.predict_proba(X_val)[:, 1] if prod_model else np.zeros(len(X_val))
        
        thresholds = [0.5, 0.6, 0.65, 0.7, 0.8]
        naked_table = self._build_performance_table(y_val, cand_probs, prod_probs, thresholds, loss_bps=40.0)
        
        # 2. Time Exit Simulation (Loss = 26 bps)
        time_exit_table = self._build_performance_table(y_val, cand_probs, prod_probs, thresholds, loss_bps=26.0)
        
        # 3. News Filter Simulation
        news_table = "N/A (No Validation Data Provided)"
        full_table = "N/A"
        
        if val_df is not None and 'news_restricted' in val_df.columns:
            # Filter out restricted rows
            mask_safe = ~val_df['news_restricted']
            
            y_safe = y_val[mask_safe]
            c_safe = cand_probs[mask_safe]
            p_safe = prod_probs[mask_safe] if prod_model else np.zeros(len(c_safe))
            
            news_table = self._build_performance_table(y_safe, c_safe, p_safe, thresholds, loss_bps=40.0)
            
            # 4. Full Strategy (News + Time Exits)
            full_table = self._build_performance_table(y_safe, c_safe, p_safe, thresholds, loss_bps=26.0)
        
        # 3. Parameters
        params = meta.get('params', {})
        
        # 4. Feature Importance (Top 5)
        imp_table = self._build_importance_table(cand_model, X_val.columns)
        
        # 5. Drift
        drift_stats = self._calc_drift(cand_probs, prod_probs)

        # Generate Markdown
        md = f"""# Titan MRM Report: Candidate {run_id}

**Date**: {timestamp}  
**Status**: {"✅ PASSED" if validation_passed else "❌ FAILED"}  
**Validation Rows**: {len(X_val)}

## 1. Parameter Sensitivity
To explore effects of parameterisation, here is the config used:
```json
{json.dumps(params, indent=2)}
```

## 2. Naked Stress Test (No Defenses)
PnL calculated with **-40bps SL**. No News Filter.

{naked_table}

## 3. Time Exit Simulation
PnL calculated with **-26bps Mean Loss** (Simulating 2h exit).

{time_exit_table}

## 4. News Filter Impact
PnL calculated with **-40bps SL**, excluding News Event windows.

{news_table}

## 5. Full Strategy Simulation (News + Time Exit)
**The Realistic PnL**. (-26bps Loss + News Filter).

{full_table}

## 6. Signal Stability & Drift
Analysis of probability distributions. Large shifts indicate instability.

*   **Diff Mean Prob**: {drift_stats['mean_diff']:.4f}
*   **Diff Std Dev**: {drift_stats['std_diff']:.4f}
*   **Correlation**: {drift_stats['corr']:.4f}
*   **PSI (Population Stability Index)**: {drift_stats.get('psi', -1):.4f} (Safe < 0.1, Alert > 0.2)

## 7. Key Drivers (Feature Importance)
Top features driving the decision.

{imp_table}
"""
        
        # Save
        path = os.path.join(self.report_dir, f"MRM_{run_id}.md")
        with open(path, 'w') as f:
            f.write(md)
            
        print(f"MRM Report generated: {path}")
        return path

    def _build_performance_table(self, y_true, p_cand, p_prod, thresholds, loss_bps=40.0):
        rows = []
        rows.append(f"| Threshold | Cand Vol | Cand WR | Cand PnL (Loss={loss_bps}) | Prod Vol | Prod WR | Prod PnL | Delta WR |")
        rows.append("|---|---|---|---|---|---|---|---|")
        
        # Ensure array indexing
        y_true = np.array(y_true)
        p_cand = np.array(p_cand)
        p_prod = np.array(p_prod)
        
        for t in thresholds:
            # Cand
            c_mask = p_cand >= t
            c_vol = c_mask.sum()
            c_wr = y_true[c_mask].mean() if c_vol > 0 else 0.0
            
            if c_vol > 0:
                c_wins = c_vol * c_wr
                c_loss = c_vol * (1 - c_wr)
                c_pnl = (c_wins * 10) - (c_loss * loss_bps)
            else:
                c_pnl = 0.0
            
            # Prod
            p_mask = p_prod >= t
            p_vol = p_mask.sum()
            p_wr = y_true[p_mask].mean() if p_vol > 0 else 0.0
            
            if p_vol > 0:
                p_wins = p_vol * p_wr
                p_loss = p_vol * (1 - p_wr)
                p_pnl = (p_wins * 10) - (p_loss * loss_bps)
            else:
                p_pnl = 0.0
            
            delta = c_wr - p_wr
            
            rows.append(f"| {t:.2f} | {c_vol} | {c_wr:.1%} | {c_pnl:,.0f} | {p_vol} | {p_wr:.1%} | {p_pnl:,.0f} | {delta:+.1%} |")
            
        return "\n".join(rows)

    def _calc_drift(self, p_cand, p_prod):
        # Basic Stats
        stats = {
            "mean_diff": np.mean(p_cand) - np.mean(p_prod),
            "std_diff": np.std(p_cand) - np.std(p_prod),
            "corr": np.corrcoef(p_cand, p_prod)[0, 1] if np.std(p_cand) > 0 and np.std(p_prod) > 0 else 0
        }
        
        # PSI (Population Stability Index)
        # Bucket data into 10 bins based on Prod distribution
        try:
            # Define bins
            bins = np.linspace(0, 1, 11)
            
            prod_counts, _ = np.histogram(p_prod, bins=bins)
            cand_counts, _ = np.histogram(p_cand, bins=bins)
            
            # Normalize to percentages
            prod_pct = prod_counts / len(p_prod)
            cand_pct = cand_counts / len(p_cand)
            
            # Avoid division by zero
            prod_pct = np.where(prod_pct == 0, 0.0001, prod_pct)
            cand_pct = np.where(cand_pct == 0, 0.0001, cand_pct)
            
            psi_values = (prod_pct - cand_pct) * np.log(prod_pct / cand_pct)
            stats['psi'] = np.sum(psi_values)
        except Exception as e:
            print(f"PSI Error: {e}")
            stats['psi'] = -1.0
            
        return stats

    def _build_importance_table(self, model, feature_names):
        # LightGBM importance
        imp = model.feature_importances_
        # Sort
        indices = np.argsort(imp)[::-1]
        
        rows = []
        rows.append("| Rank | Feature | Importance |")
        rows.append("|---|---|---|")
        
        for i in range(min(10, len(indices))):
            idx = indices[i]
            rows.append(f"| {i+1} | {feature_names[idx]} | {imp[idx]} |")
            
        return "\n".join(rows)
