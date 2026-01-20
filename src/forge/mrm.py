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
        
    def generate_report(self, cand_model, prod_model, X_val, y_val, meta, validation_passed):
        run_id = meta['run_id']
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # 1. Performance Metrics
        cand_probs = cand_model.predict_proba(X_val)[:, 1]
        prod_probs = prod_model.predict_proba(X_val)[:, 1] if prod_model else np.zeros(len(X_val))
        
        # Win Rate Analysis at various thresholds
        thresholds = [0.5, 0.6, 0.65, 0.7, 0.8]
        perf_table = self._build_performance_table(y_val, cand_probs, prod_probs, thresholds)
        
        # 2. Probability Distribution (Drift)
        drift_stats = self._calc_drift(cand_probs, prod_probs)
        
        # 3. Parameters
        params = meta.get('params', {})
        
        # 4. Feature Importance (Top 5)
        imp_table = self._build_importance_table(cand_model, X_val.columns)
        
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

## 2. Performance Matrix (Precision vs Volume)
Comparing Candidate (Cand) vs Production (Prod) across probability thresholds.

{perf_table}

## 3. Signal Stability & Drift
Analysis of probability distributions. Large shifts indicate instability.

*   **Diff Mean Prob**: {drift_stats['mean_diff']:.4f}
*   **Diff Std Dev**: {drift_stats['std_diff']:.4f}
*   **Correlation**: {drift_stats['corr']:.4f}

## 4. Key Drivers (Feature Importance)
Top features driving the decision.

{imp_table}
"""
        
        # Save
        path = os.path.join(self.report_dir, f"MRM_{run_id}.md")
        with open(path, 'w') as f:
            f.write(md)
            
        print(f"MRM Report generated: {path}")
        return path

    def _build_performance_table(self, y_true, p_cand, p_prod, thresholds):
        rows = []
        rows.append("| Threshold | Cand Vol | Cand WR | Prod Vol | Prod WR | Delta WR |")
        rows.append("|---|---|---|---|---|---|")
        
        for t in thresholds:
            # Cand
            c_mask = p_cand >= t
            c_vol = c_mask.sum()
            c_wr = y_true[c_mask].mean() if c_vol > 0 else 0.0
            
            # Prod
            p_mask = p_prod >= t
            p_vol = p_mask.sum()
            p_wr = y_true[p_mask].mean() if p_vol > 0 else 0.0
            
            delta = c_wr - p_wr
            
            rows.append(f"| {t:.2f} | {c_vol} | {c_wr:.1%} | {p_vol} | {p_wr:.1%} | {delta:+.1%} |")
            
        return "\n".join(rows)

    def _calc_drift(self, p_cand, p_prod):
        return {
            "mean_diff": np.mean(p_cand) - np.mean(p_prod),
            "std_diff": np.std(p_cand) - np.std(p_prod),
            "corr": np.corrcoef(p_cand, p_prod)[0, 1] if np.std(p_cand) > 0 and np.std(p_prod) > 0 else 0
        }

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
