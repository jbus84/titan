import pandas as pd
import numpy as np
import lightgbm as lgb
import os
import sys
import json
import subprocess
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import Parallel, delayed

from sklearn.metrics import roc_auc_score
from src.strategy.ftmo_sim import precompute_trade_outcomes, run_monte_carlo_simulation
from src.core import titan_config as t_cfg

class MRMReporter:
    """
    Generates Model Risk Management reports for Titan Models.
    Focus: Stability, Performance, Parameter Sensitivity.
    """
    def __init__(self, report_dir="models/reports"):
        self.report_dir = report_dir
        os.makedirs(self.report_dir, exist_ok=True)
        
    def generate_report(self, cand_buy, cand_sell, prod_buy, prod_sell, X_val, y_buy, y_sell, meta, validation_passed, validation_msg="", val_df=None, X_val_unscaled=None, scaler=None):
        run_id = meta['run_id']
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        pretty_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Git Metadata
        try:
            branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"]).decode().strip()
            commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()
        except:
            branch = "unknown"
            commit = "unknown"
            
        status_icon = "✅ PASSED" if validation_passed else "❌ FAILED"
        status_line = f"**Status**: {status_icon}"
        if validation_msg:
            status_line += f" ({validation_msg})"
            
        # --- PROBABILITIES ---
        # Buy
        b_c_probs = cand_buy.predict_proba(X_val)[:, 1]
        b_p_probs = prod_buy.predict_proba(X_val)[:, 1] if prod_buy else np.zeros(len(X_val))
        
        # Sell
        s_c_probs = cand_sell.predict_proba(X_val)[:, 1]
        s_p_probs = prod_sell.predict_proba(X_val)[:, 1] if prod_sell else np.zeros(len(X_val))
        
        thresholds = [0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.8]
        
        # --- DRIFT ---
        buy_drift = self._calc_drift(b_c_probs, b_p_probs)
        sell_drift = self._calc_drift(s_c_probs, s_p_probs)
        
        # --- TICK-LEVEL SIMULATION (Definitive) ---
        print("Running Tick-Level Simulation (Definitive Performance)...")
        all_trades = []
        if val_df is not None and len(val_df) > 0:
            buy_tick, buy_trades_dict, buy_fill_stats = self._build_tick_table(val_df, b_c_probs, b_p_probs, thresholds, side='BUY', meta=meta, other_probs=s_c_probs)
            sell_tick, sell_trades_dict, sell_fill_stats = self._build_tick_table(val_df, s_c_probs, s_p_probs, thresholds, side='SELL', meta=meta, other_probs=b_c_probs)
            
            # Use 0.50 threshold trades for definitive analytics
            t_key = 0.50
            buy_trades_50 = buy_trades_dict.get(t_key, [])
            sell_trades_50 = sell_trades_dict.get(t_key, [])
            all_trades = buy_trades_50 + sell_trades_50
            
            # Fill Analysis
            execution_analysis = self._build_fill_analysis(buy_fill_stats.get(0.50, {}), sell_fill_stats.get(0.50, {}))
        else:
            buy_tick = "Data Missing"
            sell_tick = "Data Missing"
        
        # --- ANALYTICS (from tick trades) ---
        if all_trades:
            monthly_table = self._build_monthly_breakdown(all_trades)
            drawdown_analysis = self._build_drawdown_analysis(all_trades)
            pair_table = self._build_pair_breakdown(all_trades)
            risk_metrics = self._build_risk_metrics(all_trades)
            behavior_analysis = self._build_behavioral_analysis(all_trades)
            # API Parity Check
            api_parity = self._verify_api_parity(cand_buy, cand_sell, X_val, meta=meta, X_val_unscaled=X_val_unscaled, scaler=scaler)
        else:
            monthly_table = "No tick data available."
            drawdown_analysis = "No tick data available."
            pair_table = "No tick data available."
            risk_metrics = "No tick data available."
            behavior_analysis = "No tick data available."
            execution_analysis = "No tick data available."
            api_parity = {"max_error": -1, "pass_rate": 0, "samples": 0}
            
        # --- MONTE CARLO ROBUSTNESS (LITE) ---
        print("Running Monte Carlo Robustness Test (Lite)...")
        mc_stats = None
        if all_trades:
            # Reconstruct candidates structure for MC engine
            # We already have 'all_trades' which are executed trades from the definitive simulation.
            # However, MC engine expects 'candidates' (pre-execution) OR we can pass executed ones if we skip precompute?
            # 'run_monte_carlo_simulation' expects PRECOMPUTED candidates (with 'result' and 'gross_pnl_bps').
            # 'all_trades' contains exactly that.
            # We can pass 'all_trades' directly to run_monte_carlo_simulation!
            try:
                mc_stats = run_monte_carlo_simulation(all_trades, n_sims=100)
            except Exception as e:
                print(f"Monte Carlo Failed: {e}")
                mc_stats = None
        
        # --- METADATA ---
        params = meta.get('params', {})
        feature_names = meta.get('features', [])
        buy_imp = self._build_importance_table(cand_buy, feature_names)
        
        # Dates
        train_start = meta.get('train_start', 'Unknown')
        train_end = meta.get('train_end', 'Unknown')
        test_start = val_df['timestamp'].min() if val_df is not None else 'Unknown'
        test_end = val_df['timestamp'].max() if val_df is not None else 'Unknown'

        # Detect target and stops
        target_sfx = meta.get('target_suffix', '_5')
        clean_sfx = target_sfx.lstrip('_')
        parts = clean_sfx.split('_')
        if len(parts) == 2:
            tp_bps = float(parts[0])
            sl_bps = float(parts[1])
        else:
            try:
                tp_bps = float(parts[0])
            except:
                tp_bps = 5.0
            sl_bps = tp_bps if tp_bps > 5.0 else 100.0
            
        # Target Horizon
        if tp_bps >= 25.0: timeout_h = 8.0
        elif tp_bps >= 20.0: timeout_h = 4.0
        else: timeout_h = 2.0
            
        md_target = target_sfx.strip('_').replace('_', '/')
        md_sl = sl_bps
        
        # --- AUC METRICS ---
        try:
            buy_auc = roc_auc_score((val_df[f"buy_label{meta.get('target_suffix', '')}"] == 1).astype(int), b_c_probs)
            sell_auc = roc_auc_score((val_df[f"sell_label{meta.get('target_suffix', '')}"] == 1).astype(int), s_c_probs)
        except Exception as e:
            print(f"Error calculating AUC: {e}")
            buy_auc = 0.5
            sell_auc = 0.5

        # Generate Markdown
        md = f"""# Titan MRM Report
    
**Run ID**: `{run_id}`  
**Date**: {pretty_date}  
**Branch**: `{branch}`  
**Commit**: `{commit}`  
{status_line}  
**Validation Set**: {len(X_val)} Rows

---

## 0. STRATEGY & DATA LINEAGE
> Summary of the data environment and execution rules used for this model audit.

### 0.1 Data Scope
*   **Training Period**: {train_start} to {train_end}
*   **Validation/Test Period (OOS)**: {test_start} to {test_end}
*   **Targeting Logic**: Asymmetric Triple Barrier (RR 2.5)
*   **Lookahead Horizon**: {timeout_h} Hours

### 0.2 Execution Protocol (Tick Simulation)
*   **Signal Basis**: {md_target} BPS (TP/SL)
*   **Entry Strategy**: **Limit Order** at Mid-price (Passive Fill).
*   **Limit Exits**: TP triggers when passive book hits target (No spread cost).
*   **Time Barrier**: {timeout_h} Hour Hard Exit (Exits at Market).
*   **Stop Loss**: {md_sl} BPS.
*   **Fixed Costs**: 0.5 BPS Commission.
*   **Fixed Costs**: 0.5 BPS Commission.

---

## 1. RAW MODEL PERFORMANCE
> Metrics centered on the model's mathematical ability to predict survival, independent of execution friction.

### 1.1 Predictive Precision (AUC / ROC)
The model's ability to rank winning signals higher than losing ones.

*   **BUY Side AUC**: {buy_auc:.4f}
*   **SELL Side AUC**: {sell_auc:.4f}

### 1.2 Target Definition
*   **Buy TP**: {tp_bps} BPS
*   **Sell TP**: {tp_bps} BPS
*   **Stop Loss**: {sl_bps} BPS


### 1.3 Signal Probability Calibration
Does the model's "Confidence Score" match real-world survival?

#### BUY Side Calibration
{self._build_calibration_table(val_df, b_c_probs, side='BUY', meta=meta)}

#### SELL Side Calibration
{self._build_calibration_table(val_df, s_c_probs, side='SELL', meta=meta)}

### 1.3 Signal Density (Recall)
How many signals are generated at each confidence level (8-bar cooldown applied).

#### BUY Signals
{self._build_recall_table(val_df, b_c_probs, thresholds, side='BUY', meta=meta)}

#### SELL Signals
{self._build_recall_table(val_df, s_c_probs, thresholds, side='SELL', meta=meta)}

---

## 2. DEFINITIVE TRADING PERFORMANCE (TICK-LEVEL)
> The exact, auditable performance using tick-level simulation including spreads, commissions, and concurrency constraints.

### 2.1 Performance Summary (Tick Simulation)
| Side | Threshold | Trades | Fill Rate | Win Rate | Net PnL (BPS) |
|---|---|---|---|---|---|
{buy_tick.strip()}
{sell_tick.strip()}

### 2.2 Monthly Breakdown (Combined @ 0.50)
{monthly_table}

### 2.3 Equity & Drawdown Analysis
{drawdown_analysis}

### 2.4 Risk Metrics (Daily Annualized)
{risk_metrics}

### 2.5 Strategy Robustness (Monte Carlo Lite)
Stochastic simulation ({mc_stats['n_sims'] if mc_stats else 'N/A'} Iterations) to test sequence risk and daily loss limits.

*   **Simulated Lot Size**: {f"{mc_stats['lot_size']:.2f}" if mc_stats else "N/A"}
*   **MC Pass Rate**: {f"{mc_stats['pass_rate']:.1%} ({int(mc_stats['pass_rate']*mc_stats['n_sims'])}/{mc_stats['n_sims']})" if mc_stats else "N/A"}
*   **Worst Daily Loss**: {f"${mc_stats['worst_max_daily_loss']:.2f}" if mc_stats else "N/A"} (Limit: $500)
*   **Avg Daily Loss**: {f"${mc_stats['avg_max_daily_loss']:.2f}" if mc_stats else "N/A"}
*   **Avg Time to Pass**: {f"{mc_stats['avg_time_to_pass']:.1f} Days" if mc_stats and mc_stats['avg_time_to_pass'] else "N/A"}

{self._plot_mc_distributions(mc_stats, timestamp_str) if mc_stats else ""}

---

## 3. ASSET & BEHAVIORAL ANALYTICS

### 3.1 Pair-Level Performance
{pair_table}

### 3.2 Trade Execution Behavior
{behavior_analysis}

### 3.3 Execution & Fill Analysis
{execution_analysis}

---

## 4. TECHNICAL CONTEXT & DRIFT

### 4.1 Key Drivers (Top 10 Features)
{buy_imp}

### 4.2 News Filter Impact
High-impact news events (CPI, NFP, FOMC) excluded from trading.
*   **Total Data Points Dropped**: {meta.get('news_dropped_points', 0):,}.
*   **Filter Logic**: +/- 30 Minutes around High Impact Events.

### 4.3 API Parity Verification
Verification of model serving via FastAPI logic. (Simulated `req -> predict -> resp`).
*   **Samples Tested**: {api_parity.get('samples', 0)}
*   **Pass Rate**: {api_parity.get('pass_rate', 0):.1%}
*   **Max Probability Error**: {api_parity.get('max_error', 1.0):.8f}

### 4.4 Model Metadata
*   **Training Period**: {train_start} to {train_end}
*   **Test Period** (OOS): {test_start} to {test_end}
*   **Model Parameters**:
```json
{json.dumps(meta.get('buy_params', params), indent=2)}
```
"""
        
        filename = f"MRM_{timestamp_str}_{run_id}.md"
        path = os.path.join(self.report_dir, filename)
        with open(path, 'w') as f:
            f.write(md)
            
        print(f"MRM Report generated: {path}")
        return path

    def _plot_mc_distributions(self, stats, run_id):
        """
        Generates distribution plots for Monte Carlo results.
        Returns Markdown string to embed images.
        """
        output_dir = "models/reports"
        plots_md = "\n### Distributions\n\n"
        
        # Ensure output directory exists for plots
        os.makedirs(output_dir, exist_ok=True)
        
        # Plot 1: Time to Pass
        if stats.get('dist_pass_times'):
            plt.figure(figsize=(10, 6))
            sns.histplot(stats['dist_pass_times'], kde=True, color='green')
            plt.title('Distribution of Time to Pass (Days)')
            plt.xlabel('Days')
            plt.ylabel('Frequency')
            plt.tight_layout()
            path = os.path.join(output_dir, f"mc_time_to_pass_{run_id}.png")
            plt.savefig(path)
            plt.close()
            plots_md += f"![Time to Pass]({os.path.basename(path)})\n\n"
            
        # Plot 2: Max Daily Loss
        if stats.get('dist_daily_losses'):
            plt.figure(figsize=(10, 6))
            # daily_losses are magnitudes (positive)
            sns.histplot(stats['dist_daily_losses'], kde=True, color='red')
            plt.axvline(x=500, color='r', linestyle='--', label='Limit ($500)')
            plt.title('Distribution of Max Daily Loss')
            plt.xlabel('Max Daily Loss ($)')
            plt.ylabel('Frequency')
            plt.legend()
            plt.tight_layout()
            path = os.path.join(output_dir, f"mc_daily_loss_{run_id}.png")
            plt.savefig(path)
            plt.close()
            plots_md += f"![Max Daily Loss]({os.path.basename(path)})\n\n"
        
        # Plot 3: Final Balance
        if stats.get('dist_balances'):
            plt.figure(figsize=(10, 6))
            sns.histplot(stats['dist_balances'], kde=True, color='blue')
            plt.title('Distribution of Final Balance')
            plt.xlabel('Balance ($)')
            plt.ylabel('Frequency')
            plt.tight_layout()
            path = os.path.join(output_dir, f"mc_final_balance_{run_id}.png")
            plt.savefig(path)
            plt.close()
            plots_md += f"![Final Balance]({os.path.basename(path)})\n\n"
        
        return plots_md

    def _apply_cooldown(self, signal_mask, pairs, cooldown):
        """Apply per-pair cooldown: one signal per pair every cooldown bars."""
        n = len(signal_mask)
        result = np.zeros(n, dtype=bool)
        last_entry = {}
        
        for i in range(n):
            if signal_mask[i]:
                pair = pairs[i]
                if pair not in last_entry or (i - last_entry[pair]) >= cooldown:
                    result[i] = True
                    last_entry[pair] = i
                    
        return result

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

    def _build_calibration_table(self, val_df, probs, side='BUY', meta=None):
        buckets = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        rows = ["| Bucket | Mean Pred Prob | Realized Win Rate | Sample Size |", "|---|---|---|---|"]
        
        target_suffix = meta.get('target_suffix', '') if meta else ''
        label_col = f"{side.lower()}_label{target_suffix}"
        if label_col not in val_df.columns:
            label_col = 'buy_label' if side == 'BUY' else 'sell_label'
            
        y_true = (val_df[label_col] == 1).astype(int).values
        
        for i in range(len(buckets)-1):
            low = buckets[i]
            high = buckets[i+1]
            mask = (probs >= low) & (probs < high)
            
            count = mask.sum()
            if count == 0:
                rows.append(f"| {low:.1f}-{high:.1f} | - | - | 0 |")
                continue
                
            mean_prob = probs[mask].mean()
            realized_wr = y_true[mask].mean()
            
            rows.append(f"| {low:.1f}-{high:.1f} | {mean_prob:.1%} | {realized_wr:.1%} | {count:,} |")
            
        return "\n".join(rows)

    def _build_recall_table(self, val_df, probs, thresholds, side='BUY', cooldown=8, meta=None):
        """Standard recall table (cumulative) but without the misleading BPS PnL."""
        rows = ["| Threshold | Signals | Win% | TP% | SL% | TO% | Count |", "|---|---|---|---|---|---|---|"]
        
        target_suffix = meta.get('target_suffix', '') if meta else ''
        label_col = f"{side.lower()}_label{target_suffix}"
        if label_col not in val_df.columns:
            label_col = 'buy_label' if side == 'BUY' else 'sell_label'
            
        y_true = val_df[label_col].astype(int).values
        pairs = val_df['pair'].values
        
        for t in thresholds:
            base_mask = (probs >= t)
            mask = self._apply_cooldown(base_mask, pairs, cooldown)
            
            total = mask.sum()
            if total == 0:
                rows.append(f"| {t:.2f} | 0 | - | 0 | 0 | 0 |")
                continue
                
            tp = (y_true[mask] == 1).sum()
            sl = (y_true[mask] == 0).sum()
            timeout = (y_true[mask] == 2).sum()
            
            wr = tp / total
            sl_rate = sl / total
            to_rate = timeout / total
            
            rows.append(f"| {t:.2f} | {total:,} | {wr:.1%} | {wr:.1%} | {sl_rate:.1%} | {to_rate:.1%} | (W:{tp}/L:{sl}/T:{timeout}) |")
            
        return "\n".join(rows)

    def _build_importance_table(self, model, feature_names):
        try:
            # LightGBM importance
            imp = model.feature_importances_
            # Sort
            indices = np.argsort(imp)[::-1]
            
            rows = []
            rows.append("| Rank | Feature | Importance |")
            rows.append("|---|---|---|")
            
            for i in range(min(10, len(indices))):
                idx = indices[i]
                # Check if feature_names is list or index
                fname = feature_names[idx] if idx < len(feature_names) else f"Feat_{idx}"
                rows.append(f"| {i+1} | {fname} | {imp[idx]} |")
                
            return "\n".join(rows)
        except Exception as e:
            return f"Error building importance table: {e}"

    def _build_tick_table(self, val_df, p_cand, p_prod, thresholds, side='BUY', meta=None, other_probs=None):
        """
        Build performance table using TICK-LEVEL simulation with Limit Entry.
        """
        rows = []
        rows.append(f"| Side | Threshold | Trades | Fill Rate | Win Rate | Net PnL |")
        rows.append("|---|---|---|---|---|---|")
        
        fill_stats = {}
        
        # Trend-Following Defaults
        tp_bps = 20.0
        sl_bps = 20.0 
        timeout_h = 4.0 # Default to 4h for 20/20 strategy
        
        if meta:
            # Detect target from suffix (e.g. _5 or _25_10)
            sfx = meta.get('target_suffix', '_5')
            # Strip leading underscore
            clean_sfx = sfx.lstrip('_')
            parts = clean_sfx.split('_')
            
            if len(parts) == 2:
                # Asymmetric case: _25_10
                tp_bps = float(parts[0])
                sl_bps = float(parts[1])
            elif len(parts) == 1 and parts[0]:
                # Symmetric case: _10
                tp_bps = float(parts[0])
                sl_bps = tp_bps if tp_bps > 5.0 else 100.0
            else:
                tp_bps = 5.0
                sl_bps = 100.0

            # Override SL if in meta
            if 'sl_bps' in meta:
                sl_bps = meta['sl_bps']
            
            # Horizon Detection
            if tp_bps >= 25.0: timeout_h = 8.0 # Match Horizon used in Label Gen
            elif tp_bps >= 20.0: timeout_h = 4.0
            else: timeout_h = 2.0 # Defensive stop for micro-scalping

            # Allow explicit override from meta
            if 'timeout_hours' in meta:
                timeout_h = meta['timeout_hours']

        print(f" DEBUG: _build_tick_table {side}")
        print(f"   p_cand max: {np.max(p_cand):.4f}, mean: {np.mean(p_cand):.4f}")
        if other_probs is not None:
            print(f"   other_probs max: {np.max(other_probs):.4f}, mean: {np.mean(other_probs):.4f}")

        use_market = os.getenv("USE_MARKET_ENTRY", "false").lower() == "true"
        entry_val = None if use_market else 0.0
        
        # Prepare candidates
        # Use .values for alignment safety
        all_candidates = []
        for i in range(len(val_df)):
            row = val_df.iloc[i]
            prob = p_cand[i]
            all_candidates.append({
                'idx': i, 'time': row['timestamp'], 'pair': row['pair'].lower(),
                'type': side, 'price': row['close'], 'tp': tp_bps, 'sl': sl_bps,
                'entry_limit_bps': entry_val, 'timeout_hours': timeout_h,
                'yyyymm': row['timestamp'].strftime('%Y%m'),
                'prob': prob, 'other_prob': other_probs[i] if other_probs is not None else 0
            })
        
        mode_str = "Market Entry" if use_market else "Limit Entry"
        print(f"  Running tick simulation for {side} ({mode_str})...")
        all_candidates = precompute_trade_outcomes(all_candidates)
        
        trades_by_threshold = {}
        for t in thresholds:
            # Raw signals at this threshold (Align with standalone validation script)
            raw_signals = [c for c in all_candidates if c['prob'] >= t]
            
            # Executed trades (those that filled his limit entry)
            executed = [c for c in raw_signals if 'result' in c]
            
            # Apply concurrency
            executed.sort(key=lambda x: x['time'])
            final_trades = []
            pair_avail = {}
            for c in executed:
                p, entry = c['pair'], c['time'].replace(tzinfo=None) if hasattr(c['time'], 'tzinfo') else c['time']
                if p not in pair_avail or entry >= pair_avail[p]:
                    final_trades.append(c)
                    exit_time = c['sim_exit_time'].replace(tzinfo=None) if hasattr(c['sim_exit_time'], 'tzinfo') else c['sim_exit_time']
                    pair_avail[p] = exit_time
            
            n_signals = len(raw_signals)
            n_trades = len(final_trades)
            fill_rate = n_trades / n_signals if n_signals > 0 else 0
            
            # Collect Fill Stats per Pair for this threshold
            t_pair_stats = {}
            for c in raw_signals:
                p = c['pair']
                if p not in t_pair_stats:
                    t_pair_stats[p] = {'signals': 0, 'fills': 0}
                t_pair_stats[p]['signals'] += 1
                
            for c in final_trades:
                p = c['pair']
                t_pair_stats[p]['fills'] += 1
            
            fill_stats[t] = t_pair_stats
            
            print(f"    Threshold {t:.2f}: {n_signals} signals, {len(executed)} executed, {n_trades} final trades")

            if n_trades == 0:
                rows.append(f"| {side} | {t:.2f} | 0 | 0% | - | 0 |")
                continue
                
            gross_pnl = sum(c.get('gross_pnl_bps', 0) for c in final_trades)
            wins = sum(1 for c in final_trades if c.get('result') == 'WIN')
            win_rate = wins / n_trades if n_trades > 0 else 0
            
            # Net = Gross - Commissions (0.5 bps)
            net_pnl = gross_pnl - (0.5 * n_trades)
            
            rows.append(f"| {side} | {t:.2f} | {n_trades:,} | {fill_rate:.1%} | {win_rate:.1%} | {net_pnl:,.0f} |")
            trades_by_threshold[t] = final_trades
            
        table_body = "\n".join(rows[2:]) # Skip headers from Rows list
        return table_body, trades_by_threshold, fill_stats

    def _build_monthly_breakdown(self, trades):
        """Build monthly PnL breakdown from tick simulation trades."""
        if not trades:
            return "No trades to analyze."
            
        monthly = {}
        for t in trades:
            m = t['time'].strftime('%Y-%m')
            if m not in monthly:
                monthly[m] = {'gross': 0, 'net': 0, 'count': 0, 'wins': 0}
            gross = t.get('gross_pnl_bps', 0)
            cost = 0.5
            monthly[m]['gross'] += gross
            monthly[m]['net'] += gross - cost
            monthly[m]['count'] += 1
            if t.get('result') == 'WIN':
                monthly[m]['wins'] += 1
                
        rows = ["| Month | Trades | Win Rate | Net PnL |", "|---|---|---|---|"]
        for m in sorted(monthly.keys()):
            d = monthly[m]
            wr = d['wins'] / d['count'] if d['count'] > 0 else 0
            rows.append(f"| {m} | {d['count']:,} | {wr:.1%} | {d['net']:,.0f} |")
            
        return "\n".join(rows)

    def _build_drawdown_analysis(self, trades):
        """Calculate max drawdown and max daily drawdown from trade sequence."""
        if not trades:
            return "No trades to analyze."
            
        # Sort by time
        trades_sorted = sorted(trades, key=lambda x: x['time'])
        
        # Build equity curve and track daily PnL
        equity = 0
        peak = 0
        max_dd = 0
        dd_start = None
        max_dd_period = None
        
        daily_pnl = {}  # date -> net pnl
        
        for t in trades_sorted:
            net = t.get('gross_pnl_bps', 0) - 0.5
            equity += net
            
            # Track daily PnL
            day = t['time'].strftime('%Y-%m-%d')
            if day not in daily_pnl:
                daily_pnl[day] = 0
            daily_pnl[day] += net
            
            if equity > peak:
                peak = equity
                dd_start = t['time']
            
            dd = peak - equity
            if dd > max_dd:
                max_dd = dd
                max_dd_period = (dd_start, t['time'])
        
        final_equity = equity
        
        # Find worst day
        if daily_pnl:
            worst_day = min(daily_pnl.items(), key=lambda x: x[1])
            worst_day_date = worst_day[0]
            worst_day_pnl = worst_day[1]
        else:
            worst_day_date = "N/A"
            worst_day_pnl = 0
        
        # Peak-to-trough percentage (safe division)
        dd_pct = (max_dd / peak * 100) if peak > 0 else 0
        
        return f"""
*   **Final Equity**: {final_equity:,.0f} BPS
*   **Peak Equity**: {peak:,.0f} BPS
*   **Max Drawdown**: {max_dd:,.0f} BPS ({dd_pct:.1f}% of peak)
*   **Max Daily Drawdown**: {worst_day_pnl:,.0f} BPS (on {worst_day_date})
"""

    def _build_pair_breakdown(self, trades):
        """Build per-pair performance breakdown."""
        if not trades:
            return "No trades to analyze."
            
        pairs = {}
        for t in trades:
            p = t['pair'].upper()
            if p not in pairs:
                pairs[p] = {'gross': 0, 'net': 0, 'count': 0, 'wins': 0}
            gross = t.get('gross_pnl_bps', 0)
            cost = 0.5
            pairs[p]['gross'] += gross
            pairs[p]['net'] += gross - cost
            pairs[p]['count'] += 1
            if t.get('result') == 'WIN':
                pairs[p]['wins'] += 1
                
        rows = ["| Pair | Trades | Win Rate | Net PnL |", "|---|---|---|---|"]
        for p in sorted(pairs.keys(), key=lambda x: pairs[x]['net'], reverse=True):
            d = pairs[p]
            wr = d['wins'] / d['count'] if d['count'] > 0 else 0
            rows.append(f"| {p} | {d['count']:,} | {wr:.1%} | {d['net']:,.0f} |")
            
        return "\n".join(rows)
        
    def _build_fill_analysis(self, buy_stats, sell_stats):
        """Build per-pair fill rate analysis table."""
        rows = ["| Pair | Side | Signals | Fills | Fill Rate |", "|---|---|---|---|---|"]
        
        all_pairs = sorted(set(list(buy_stats.keys()) + list(sell_stats.keys())))
        
        for p in all_pairs:
            # Buy
            b = buy_stats.get(p, {'signals': 0, 'fills': 0})
            if b['signals'] > 0:
                fr = b['fills'] / b['signals']
                rows.append(f"| {p.upper()} | BUY | {b['signals']:,} | {b['fills']:,} | {fr:.1%} |")
            
            # Sell
            s = sell_stats.get(p, {'signals': 0, 'fills': 0})
            if s['signals'] > 0:
                fr = s['fills'] / s['signals']
                rows.append(f"| {p.upper()} | SELL | {s['signals']:,} | {s['fills']:,} | {fr:.1%} |")
                
        return "\n".join(rows)

    def _build_behavioral_analysis(self, trades):
        """Analyze trading behavior for Micro-Scalping."""
        if not trades:
            return "No trades to analyze."
            
        win_durs, loss_durs = [], []
        exit_reasons = {'WIN': 0, 'LOSS': 0, 'TIMEOUT': 0}
        pnls = []
        
        for t in sorted(trades, key=lambda x: x['time']):
            res = t.get('result', 'TIMEOUT')
            exit_reasons[res] = exit_reasons.get(res, 0) + 1
            
            # Duration
            entry = t['time'].replace(tzinfo=None) if hasattr(t['time'], 'tzinfo') else t['time']
            exit_t = t['sim_exit_time'].replace(tzinfo=None) if hasattr(t['sim_exit_time'], 'tzinfo') else t['sim_exit_time']
            mins = (exit_t - entry).total_seconds() / 60
            if res == 'WIN': win_durs.append(mins)
            else: loss_durs.append(mins)
            
            # Pnl
            pnls.append(t.get('gross_pnl_bps', 0) - 0.5)
            
        tot = len(trades)
        tp_pct = exit_reasons['WIN'] / tot
        sl_pct = exit_reasons['LOSS'] / tot
        to_pct = exit_reasons['TIMEOUT'] / tot
        
        avg_win = np.mean([p for p in pnls if p > 0]) if any(p > 0 for p in pnls) else tp_bps
        avg_loss = abs(np.mean([p for p in pnls if p < 0])) if any(p < 0 for p in pnls) else sl_bps
        
        rr = avg_win / avg_loss if avg_loss > 0 else 0
        wr = exit_reasons['WIN'] / tot
        expectancy = (wr * rr) - (1 - wr)
        
        return f"""
*   **Exit Breakdown**: TP {tp_pct:.1%} | SL {sl_pct:.1%} | Timeout {to_pct:.1%}
*   **Avg Duration**: Wins {np.mean(win_durs):.1f}m | Losses {np.mean(loss_durs):.1f}m
*   **Micro-Expectancy**: {expectancy:.2f} R
*   **Efficiency Ratio**: {avg_win:.2f} bps / {avg_loss:.2f} bps (Net)
"""

    def _build_risk_metrics(self, trades):
        """Calculate risk-adjusted metrics using DAILY PnL (correct methodology)."""
        if not trades:
            return "No trades to analyze."
            
        # --- AGGREGATE TO DAILY PnL ---
        daily_pnl = {}
        for t in trades:
            day = t['time'].strftime('%Y-%m-%d')
            net = t.get('gross_pnl_bps', 0) - 0.5
            if day not in daily_pnl:
                daily_pnl[day] = 0
            daily_pnl[day] += net
        
        daily_returns = list(daily_pnl.values())
        n_days = len(daily_returns)
        
        if n_days < 2:
            return "Insufficient data for risk metrics (need 2+ trading days)."
        
        # --- SHARPE (Daily, annualized) ---
        mean_daily = np.mean(daily_returns)
        std_daily = np.std(daily_returns, ddof=1)  # Sample std
        sharpe = (mean_daily / std_daily) * np.sqrt(252) if std_daily > 0 else 0
        
        # --- SORTINO (Daily, annualized) ---
        negative_days = [d for d in daily_returns if d < 0]
        downside_std = np.std(negative_days, ddof=1) if len(negative_days) > 1 else 0
        sortino = (mean_daily / downside_std) * np.sqrt(252) if downside_std > 0 else 0
        
        # --- PER-TRADE STATS (still useful) ---
        net_pnls = [t.get('gross_pnl_bps', 0) - 0.5 for t in trades]
        mean_trade = np.mean(net_pnls)
        
        # Profit Factor
        gross_profit = sum(p for p in net_pnls if p > 0)
        gross_loss = abs(sum(p for p in net_pnls if p < 0))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        
        # Average Win/Loss
        wins = [p for p in net_pnls if p > 0]
        losses = [p for p in net_pnls if p < 0]
        avg_win = np.mean(wins) if wins else 0
        avg_loss = np.mean(losses) if losses else 0
        
        return f"""
*   **Trading Days**: {n_days}
*   **Mean Daily PnL**: {mean_daily:.1f} BPS
*   **Daily Volatility**: {std_daily:.1f} BPS
*   **Sharpe Ratio** (daily, annualized): {sharpe:.2f}
*   **Sortino Ratio** (daily, annualized): {sortino:.2f}
*   **Profit Factor**: {profit_factor:.2f}
*   **Mean Trade**: {mean_trade:.2f} BPS
*   **Avg Win**: +{avg_win:.1f} BPS | **Avg Loss**: {avg_loss:.1f} BPS
"""

    def _verify_api_parity(self, cand_buy, cand_sell, X_val, meta, X_val_unscaled=None, scaler=None, sample_size=50):
        """
        Verify that API calls match offline predictions.
        Simulates the full API prediction pipeline including schema validation.
        """
        print("Verifying API Parity (Simulation)...")
        import asyncio
        from src.api.main import predict, models
        from src.schemas.prediction import PredictionRequest, TitanFeatures
        
        # Inject models into API Global State
        models['buy'] = cand_buy
        models['sell'] = cand_sell
        if scaler:
            models['scaler'] = scaler
        
        # Sample Data (Ensure we use .values for row indexing)
        X_val_arr = X_val.values if hasattr(X_val, 'values') else X_val
        X_val_unscaled_arr = X_val_unscaled.values if hasattr(X_val_unscaled, 'values') else X_val_unscaled
        
        if len(X_val_arr) > sample_size:
            indices = np.random.choice(len(X_val_arr), sample_size, replace=False)
            sample_scaled = X_val_arr[indices]
            sample_unscaled = X_val_unscaled_arr[indices] if X_val_unscaled_arr is not None else None
        else:
            sample_scaled = X_val_arr
            sample_unscaled = X_val_unscaled_arr
            indices = np.arange(len(X_val_arr))
            
        max_error = 0.0
        passed_count = 0
        total_count = 0
        
        # Get required fields from Schema
        required_fields = TitanFeatures.__fields__.keys()
        
        feature_names = meta.get('features', [])
        for i in range(len(sample_scaled)):
            total_count += 1
            row_arr_scaled = sample_scaled[i]
            row_arr_unscaled = sample_unscaled[i] if sample_unscaled is not None else row_arr_scaled
            
            # 1. Build Feature Dict from UNSCALED data for API
            feat_dict = {}
            for j, name in enumerate(feature_names):
                if j < len(row_arr_unscaled):
                    feat_dict[name] = float(row_arr_unscaled[j])
            
            # 2. Fill missing schema fields with 0.0 (dummy) 
            for field in required_fields:
                if field not in feat_dict:
                    feat_dict[field] = 0.0
            
            try:
                # Construct Request
                features = TitanFeatures(**feat_dict)
                req = PredictionRequest(
                    pair="TEST",
                    timestamp=datetime.utcnow(),
                    features=features,
                    check_news=False 
                )
                
                # Call API (Async)
                try:
                    resp = asyncio.run(predict(req))
                except Exception:
                    resp = {'buy_prob': -1, 'sell_prob': -1}
                
                # Offline Calculation
                # Use current row_arr_scaled reshape for direct prediction (since model needs scaled)
                row_input = row_arr_scaled.reshape(1, -1)
                off_buy = float(cand_buy.predict_proba(row_input)[0][1])
                off_sell = float(cand_sell.predict_proba(row_input)[0][1])
                
                # Check Parity
                api_buy = resp.get('buy_prob', -1)
                api_sell = resp.get('sell_prob', -1)
                
                if api_buy == -1: # Skip if API failed
                    continue

                err = max(abs(api_buy - off_buy), abs(api_sell - off_sell))
                if err > max_error:
                    max_error = err
                    
                if err < 1e-4: # Tolerance
                    passed_count += 1
                    
            except Exception as e:
                print(f"API Parity Error on row {idx}: {e}")
                # Treat exception as max error
                max_error = 1.0
                
        pass_rate = (passed_count / total_count) if total_count > 0 else 0
        print(f"API Parity Results: Max Error={max_error:.6f}, Pass Rate={pass_rate:.1%}")
        
        return {
            "max_error": max_error,
            "pass_rate": pass_rate,
            "samples": total_count
        }

