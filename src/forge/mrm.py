import pandas as pd
import numpy as np
import lightgbm as lgb
import os
import sys
import json
import subprocess
from datetime import datetime, timedelta

# Add ftmo to path for ftmo_sim imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../ftmo')))
from ftmo_sim import precompute_trade_outcomes

class MRMReporter:
    """
    Generates Model Risk Management reports for Titan Models.
    Focus: Stability, Performance, Parameter Sensitivity.
    """
    def __init__(self, report_dir="models/reports"):
        self.report_dir = report_dir
        os.makedirs(self.report_dir, exist_ok=True)
        
    def generate_report(self, cand_buy, cand_sell, prod_buy, prod_sell, X_val, y_buy, y_sell, meta, validation_passed, validation_msg="", val_df=None):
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
        
        # --- OUTCOMES ---
        outcomes_df = None
        if val_df is not None:
             outcomes_df = self._compute_path_outcomes(val_df)
        
        thresholds = [0.5, 0.6, 0.65, 0.7, 0.8]
        
        # --- BUY SIDE STATISTICS ---
        # 1. Naked (16-bar target)
        if outcomes_df is not None:
            buy_naked = self._build_simulated_table(outcomes_df, b_c_probs, b_p_probs, thresholds, direction='long', horizon=16)
        else:
            buy_naked = "Data Missing"
        
        # 2. Time Exit (8-bar path)
        if outcomes_df is not None:
            buy_time_exit = self._build_simulated_table(outcomes_df, b_c_probs, b_p_probs, thresholds, direction='long', horizon=8)
        else:
            buy_time_exit = "Data Missing"
            
        # --- SELL SIDE STATISTICS ---
        # 1. Naked (16-Bar)
        if outcomes_df is not None:
            sell_naked = self._build_simulated_table(outcomes_df, s_c_probs, s_p_probs, thresholds, direction='short', horizon=16)
        else:
            sell_naked = "Data Missing"
        
        # 2. Time Exit (8-Bar)
        if outcomes_df is not None:
            sell_time_exit = self._build_simulated_table(outcomes_df, s_c_probs, s_p_probs, thresholds, direction='short', horizon=8)
        else:
            sell_time_exit = "Data Missing"
            
        # --- DRIFT ---
        buy_drift = self._calc_drift(b_c_probs, b_p_probs)
        sell_drift = self._calc_drift(s_c_probs, s_p_probs)
        
        # --- TICK-LEVEL SIMULATION (Definitive) ---
        print("Running Tick-Level Simulation (Definitive Performance)...")
        all_trades = []
        if val_df is not None and len(val_df) > 0:
            buy_tick, buy_trades_dict = self._build_tick_table(val_df, b_c_probs, b_p_probs, thresholds, side='BUY')
            sell_tick, sell_trades_dict = self._build_tick_table(val_df, s_c_probs, s_p_probs, thresholds, side='SELL')
            
            # Use 0.65 threshold trades for detailed analytics
            t_key = 0.65
            buy_trades_65 = buy_trades_dict.get(t_key, [])
            sell_trades_65 = sell_trades_dict.get(t_key, [])
            all_trades = buy_trades_65 + sell_trades_65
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
            api_parity = self._verify_api_parity(cand_buy, cand_sell, X_val)
        else:
            monthly_table = "No tick data available."
            drawdown_analysis = "No tick data available."
            pair_table = "No tick data available."
            risk_metrics = "No tick data available."
            behavior_analysis = "No tick data available."
            api_parity = {"max_error": -1, "pass_rate": 0, "samples": 0}
        
        # --- METADATA ---
        params = meta.get('params', {})
        buy_imp = self._build_importance_table(cand_buy, X_val.columns)
        
        # Dates
        train_start = meta.get('train_start', 'Unknown')
        train_end = meta.get('train_end', 'Unknown')
        test_start = val_df['timestamp'].min() if val_df is not None else 'Unknown'
        test_end = val_df['timestamp'].max() if val_df is not None else 'Unknown'
        
        # Generate Markdown
        md = f"""# Titan MRM Report

**Run ID**: `{run_id}`  
**Date**: {pretty_date}  
**Branch**: `{branch}`  
**Commit**: `{commit}`  
{status_line}  
**Validation Set**: {len(X_val)} Rows

## 1. Definitions & Scope 📚

### Periods
*   **Training Period**: {train_start} to {train_end}
*   **Test Period** (OOS): {test_start} to {test_end}

### Targets & Exit Conditions
*   **Target Definitions**:
    *   **Buy**: +10bps Gain (TP)
    *   **Sell**: -10bps Drop (TP)
    *   **Stop Loss**: 40bps Adverse Excursion (SL)
*   **Stress Test Types**:
    *   **Naked (16-Bar)**: Simulates a 4-hour holding period. Exit at TP or SL. If neither hit, position closes at Bar 16.
    *   **Time Exit (8-Bar)**: Simulates a 2-hour holding period. Exit at TP or SL. If neither hit, position closes at Bar 8 (Time Exit).
    
### Model Parameters
```json
{json.dumps(params, indent=2)}
```

---

## 2. BUY SIDE ANALYSIS 🟢

### 2.1 Naked Stress Test (16-Bar Horizon)
Simulated PnL (TP=10, SL=40, Close@16).
{buy_naked}

### 2.2 Time Exit Simulation (8-Bar Horizon)
Simulated PnL (TP=10, SL=40, Close@8). **Real Strategy Logic**.
{buy_time_exit}

### 2.3 Stability
*   **PSI**: {buy_drift.get('psi', -1):.4f}

---

## 3. SELL SIDE ANALYSIS 🔴

### 3.1 Naked Stress Test (16-Bar Horizon)
Simulated PnL (TP=10, SL=40, Close@16).
{sell_naked}

### 3.2 Time Exit Simulation (8-Bar Horizon)
Simulated PnL (TP=10, SL=40, Close@8). **Real Strategy Logic**.
{sell_time_exit}

### 3.3 Stability
*   **PSI**: {sell_drift.get('psi', -1):.4f}

---

## 4. DEFINITIVE PERFORMANCE (Tick-Level) 🎯

> **This is the exact, auditable performance using tick-level simulation.**
> Includes: Concurrency (1 trade/pair), Actual TP/SL timing, Spreads, Commissions.

### 4.1 Buy Side (Tick Simulation)
{buy_tick}

### 4.2 Sell Side (Tick Simulation)
{sell_tick}

---

## 5. Monthly Performance 📅

Performance breakdown by month (Threshold 0.65, Combined Buy+Sell).

{monthly_table}

---

## 6. Drawdown Analysis 📉

{drawdown_analysis}

---

## 7. Pair-Level Performance 💱

Sorted by Net PnL (descending).

{pair_table}

---

## 8. Risk Metrics 📊

{risk_metrics}

---

## 9. Behavioral Analysis 🧠

Psychological and efficiency metrics.

{behavior_analysis}

---

## 10. Key Drivers
Top features (Buy Model).

{buy_imp}

---

## 11. News Filter Analysis 📰

High-impact news events (CPI, NFP, FOMC) excluded from trading.

*   **Total Data Points Dropped**: {meta.get('news_dropped_points', 'N/A'):,}
*   **Filter Logic**: +/- 30 Minutes around High Impact Events.
*   **Pairs Affected**: All USD, GBP, EUR pairs during major announcements.

---

## 12. API Serving Parity 🔄

Verification of model serving via FastAPI logic. (Simulated `req -> predict -> resp`).

*   **Samples Tested**: {api_parity.get('samples', 0)}
*   **Pass Rate**: {api_parity.get('pass_rate', 0):.1%} (Exact Match < 1e-5 error)
*   **Max Probability Error**: {api_parity.get('max_error', 1.0):.8f}
"""
        
        filename = f"MRM_{timestamp_str}_{run_id}.md"
        path = os.path.join(self.report_dir, filename)
        with open(path, 'w') as f:
            f.write(md)
            
        print(f"MRM Report generated: {path}")
        return path

    def _build_performance_table(self, y_true, p_cand, p_prod, thresholds, loss_bps=40.0):
        # Traditional method using Binary Target (y_true)
        rows = []
        rows.append(f"| Threshold | Cand Vol | Cand WR | Cand PnL (Loss={loss_bps}) | Prod Vol | Prod WR | Prod PnL | Delta WR |")
        rows.append("|---|---|---|---|---|---|---|---|")
        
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

    def _compute_path_outcomes(self, df):
        """
        Compute forward outcomes for Time Exit logic (8-bar) AND Naked logic (16-bar).
        """
        # 8-Bar (120m)
        indexer_8 = pd.api.indexers.FixedForwardWindowIndexer(window_size=8)
        high_8 = df['high'].rolling(window=indexer_8).max()
        low_8 = df['low'].rolling(window=indexer_8).min()
        close_8 = df['close'].shift(-8)
        
        # 16-Bar (240m)
        indexer_16 = pd.api.indexers.FixedForwardWindowIndexer(window_size=16)
        high_16 = df['high'].rolling(window=indexer_16).max()
        low_16 = df['low'].rolling(window=indexer_16).min()
        close_16 = df['close'].shift(-16)
        
        entry = df['close']
        
        outcomes = pd.DataFrame()
        
        # --- 8 BAR ---
        # Long
        outcomes['long_max_gain_8'] = (high_8 - entry) / entry * 10000
        outcomes['long_max_loss_8'] = (low_8 - entry) / entry * 10000
        outcomes['long_final_8'] = (close_8 - entry) / entry * 10000
        # Short
        outcomes['short_max_gain_8'] = (entry - low_8) / entry * 10000
        outcomes['short_max_loss_8'] = (entry - high_8) / entry * 10000
        outcomes['short_final_8'] = (entry - close_8) / entry * 10000
        
        # --- 16 BAR ---
        # Long
        outcomes['long_max_gain_16'] = (high_16 - entry) / entry * 10000
        outcomes['long_max_loss_16'] = (low_16 - entry) / entry * 10000
        outcomes['long_final_16'] = (close_16 - entry) / entry * 10000
        # Short
        outcomes['short_max_gain_16'] = (entry - low_16) / entry * 10000
        outcomes['short_max_loss_16'] = (entry - high_16) / entry * 10000
        outcomes['short_final_16'] = (entry - close_16) / entry * 10000
        
        # Include pair for per-pair deduplication
        outcomes['pair'] = df['pair'].values
        
        return outcomes

    def _build_simulated_table(self, outcomes, p_cand, p_prod, thresholds, direction='long', horizon=8):
        rows = []
        rows.append(f"| Threshold | Cand Vol | Cand WR | Cand PnL | Prod Vol | Prod WR | Prod PnL | Delta PnL |")
        rows.append("|---|---|---|---|---|---|---|---|")
        
        # Select Columns based on Direction and Horizon
        prefix = 'long' if direction == 'long' else 'short'
        col_max_gain = f"{prefix}_max_gain_{horizon}"
        col_max_loss = f"{prefix}_max_loss_{horizon}"
        col_final = f"{prefix}_final_{horizon}"
        
        sl_mask = outcomes[col_max_loss] <= -40.0
        tp_mask = (outcomes[col_max_gain] >= 10.0) & (~sl_mask)
        
        # Vectorized PnL
        pnl_vector = outcomes[col_final].copy()
        pnl_vector[tp_mask] = 10.0
        pnl_vector[sl_mask] = -40.0
        
        win_vector = (pnl_vector > 0).astype(int)
        
        # Per-pair cooldown (8 bars)
        pairs = outcomes['pair'].values
        cooldown = 8
        
        for t in thresholds:
            # Cand
            base_mask = np.array(p_cand >= t)
            c_mask = self._apply_cooldown(base_mask, pairs, cooldown)
            c_vol = c_mask.sum()
            c_pnl = pnl_vector[c_mask].sum() if c_vol > 0 else 0
            c_wr = win_vector[c_mask].mean() if c_vol > 0 else 0
            
            # Prod
            base_mask_p = np.array(p_prod >= t)
            p_mask = self._apply_cooldown(base_mask_p, pairs, cooldown)
            p_vol = p_mask.sum()
            p_pnl = pnl_vector[p_mask].sum() if p_vol > 0 else 0
            p_wr = win_vector[p_mask].mean() if p_vol > 0 else 0
            
            delta = c_pnl - p_pnl
            rows.append(f"| {t:.2f} | {c_vol} | {c_wr:.1%} | {c_pnl:,.0f} | {p_vol} | {p_wr:.1%} | {p_pnl:,.0f} | {delta:,.0f} |")
            
        return "\n".join(rows)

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

    def _build_tick_table(self, val_df, p_cand, p_prod, thresholds, side='BUY'):
        """
        Build performance table using TICK-LEVEL simulation.
        This is the definitive, exact performance measurement.
        """
        rows = []
        rows.append(f"| Threshold | Trades | Win Rate | Gross PnL | Net PnL |")
        rows.append("|---|---|---|---|---|")
        
        # Prepare all candidates for this side
        all_candidates = []
        for i, row in val_df.iterrows():
            prob = p_cand[i] if hasattr(p_cand, '__getitem__') else p_cand.iloc[i]
            all_candidates.append({
                'idx': i,
                'time': row['timestamp'],
                'pair': row['pair'].lower(),
                'type': side,
                'price': row['close'],
                'tp': 10.0,
                'sl': 40.0,
                'yyyymm': row['timestamp'].strftime('%Y%m'),
                'prob': prob
            })
        
        # Pre-compute tick outcomes for ALL candidates (expensive but accurate)
        print(f"  Running tick simulation for {side} ({len(all_candidates)} candidates)...")
        all_candidates = precompute_trade_outcomes(all_candidates)
        
        # Filter to executed trades only
        executed = [c for c in all_candidates if 'sim_exit_time' in c]
        print(f"  Executed: {len(executed)}")
        
        trades_by_threshold = {}
        for t in thresholds:
            # Filter by threshold
            signals = [c for c in executed if c['prob'] >= t]
            
            # Apply concurrency: one trade per pair at a time
            signals.sort(key=lambda x: x['time'])
            final_trades = []
            pair_avail = {}
            
            for c in signals:
                p = c['pair']
                entry = c['time']
                
                # Ensure timezone consistency
                if hasattr(entry, 'tzinfo') and entry.tzinfo is not None:
                    entry = entry.replace(tzinfo=None)
                
                if p not in pair_avail:
                    pair_avail[p] = entry - timedelta(seconds=1)
                    
                if entry >= pair_avail[p]:
                    final_trades.append(c)
                    exit_time = c['sim_exit_time']
                    if hasattr(exit_time, 'tzinfo') and exit_time.tzinfo is not None:
                        exit_time = exit_time.replace(tzinfo=None)
                    pair_avail[p] = exit_time
            
            # Calculate PnL
            n_trades = len(final_trades)
            if n_trades == 0:
                rows.append(f"| {t:.2f} | 0 | - | 0 | 0 |")
                continue
                
            gross_pnl = sum(c.get('gross_pnl_bps', 0) for c in final_trades)
            wins = sum(1 for c in final_trades if c.get('result') == 'WIN')
            win_rate = wins / n_trades if n_trades > 0 else 0
            
            # Net = Gross - Costs (0.5 bps commission + exit spread)
            costs = sum(0.5 + c.get('exit_spread_bps', 0) for c in final_trades)
            net_pnl = gross_pnl - costs
            
            rows.append(f"| {t:.2f} | {n_trades:,} | {win_rate:.1%} | {gross_pnl:,.0f} | {net_pnl:,.0f} |")
            trades_by_threshold[t] = final_trades
            
        return "\n".join(rows), trades_by_threshold  # Return dict of trades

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
            cost = 0.5 + t.get('exit_spread_bps', 0)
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
            net = t.get('gross_pnl_bps', 0) - 0.5 - t.get('exit_spread_bps', 0)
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
            cost = 0.5 + t.get('exit_spread_bps', 0)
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

    def _build_behavioral_analysis(self, trades):
        """Analyze trading behavior: Duration, Streaks, Expectancy."""
        if not trades:
            return "No trades to analyze."
            
        # 1. Duration Analysis
        win_durations = []
        loss_durations = []
        
        # 2. Streak Analysis
        streaks = []
        current_streak = 0
        current_type = None # 'W' or 'L'
        
        # 3. Expectancy
        pnls = []
        
        for t in sorted(trades, key=lambda x: x['time']):
            # Duration
            entry = t['time']
            exit_time = t.get('sim_exit_time')
            if entry and exit_time:
                # Ensure timezone consistency
                if hasattr(entry, 'tzinfo') and entry.tzinfo is not None:
                    entry = entry.replace(tzinfo=None)
                if hasattr(exit_time, 'tzinfo') and exit_time.tzinfo is not None:
                    exit_time = exit_time.replace(tzinfo=None)
                    
                minutes = (exit_time - entry).total_seconds() / 60
                if t['result'] == 'WIN':
                    win_durations.append(minutes)
                else:
                    loss_durations.append(minutes)
            
            # Streak
            res = 'W' if t.get('gross_pnl_bps', 0) > 0 else 'L'
            if res == current_type:
                current_streak += 1
            else:
                if current_streak > 0:
                    streaks.append((current_type, current_streak))
                current_streak = 1
                current_type = res
                
            # Expectancy
            net = t.get('gross_pnl_bps', 0) - 0.5 - t.get('exit_spread_bps', 0)
            pnls.append(net)
            
        # Append last streak
        if current_streak > 0:
            streaks.append((current_type, current_streak))
            
        # Calc Stats
        avg_win_time = np.mean(win_durations) if win_durations else 0
        avg_loss_time = np.mean(loss_durations) if loss_durations else 0
        
        max_win_streak = max([s[1] for s in streaks if s[0] == 'W'], default=0)
        max_loss_streak = max([s[1] for s in streaks if s[0] == 'L'], default=0)
        
        avg_win = np.mean([p for p in pnls if p > 0]) if any(p > 0 for p in pnls) else 0
        avg_loss = abs(np.mean([p for p in pnls if p < 0])) if any(p < 0 for p in pnls) else 0
        
        risk_reward = avg_win / avg_loss if avg_loss > 0 else 0
        win_rate = len([p for p in pnls if p > 0]) / len(pnls) if pnls else 0
        expectancy = (win_rate * risk_reward) - (1 - win_rate)
        
        # SQN = sqrt(N) * Expectancy
        sqn = np.sqrt(len(pnls)) * expectancy
        
        return f"""
*   **Avg Hold Time**: Wins {avg_win_time:.1f}m | Losses {avg_loss_time:.1f}m
*   **Max Consecutive**: Wins {max_win_streak} | Losses {max_loss_streak}
*   **Risk:Reward Ratio**: 1:{risk_reward:.2f}
*   **Expectancy**: {expectancy:.2f} R
*   **SQN**: {sqn:.2f} {'(Easy Trade)' if sqn > 3 else '(Average)' if sqn > 2 else '(Hard)'}
"""

    def _build_risk_metrics(self, trades):
        """Calculate risk-adjusted metrics using DAILY PnL (correct methodology)."""
        if not trades:
            return "No trades to analyze."
            
        # --- AGGREGATE TO DAILY PnL ---
        daily_pnl = {}
        for t in trades:
            day = t['time'].strftime('%Y-%m-%d')
            net = t.get('gross_pnl_bps', 0) - 0.5 - t.get('exit_spread_bps', 0)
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
        net_pnls = [t.get('gross_pnl_bps', 0) - 0.5 - t.get('exit_spread_bps', 0) for t in trades]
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

    def _verify_api_parity(self, cand_buy, cand_sell, X_val, sample_size=50):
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
        
        # Sample Data
        if len(X_val) > sample_size:
            sample = X_val.sample(sample_size, random_state=42)
        else:
            sample = X_val
            
        max_error = 0.0
        passed_count = 0
        total_count = 0
        
        # Get required fields from Schema
        required_fields = TitanFeatures.__fields__.keys()
        
        for idx, row in sample.iterrows():
            total_count += 1
            # Build Feature Dict
            # 1. Start with actual data
            feat_dict = row.to_dict()
            
            # 2. Fill missing schema fields with 0.0 (dummy) 
            # The model will ignore them if not trained on them, 
            # but Pydantic requires them.
            for field in required_fields:
                if field not in feat_dict:
                    feat_dict[field] = 0.0
            
            # 3. Ensure float
            feat_dict = {k: float(v) for k, v in feat_dict.items()}
            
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
                # Ensure no event loop conflict
                try:
                    resp = asyncio.run(predict(req))
                except RuntimeError:
                     # If loop already running (e.g. nested), just run strict
                     # But here we are in script mode.
                     # Fallback to direct call if needed (but predict is async)
                     # Actually pipeline is sync, so asyncio.run is fine.
                     pass 
                
                # Offline Calculation
                # Re-select only model features from the row
                row_df = pd.DataFrame([row])
                off_buy = float(cand_buy.predict_proba(row_df)[0][1])
                off_sell = float(cand_sell.predict_proba(row_df)[0][1])
                
                # Check Parity
                api_buy = resp['buy_prob']
                api_sell = resp['sell_prob']
                
                err = max(abs(api_buy - off_buy), abs(api_sell - off_sell))
                if err > max_error:
                    max_error = err
                    
                if err < 1e-5: # Floating point tolerance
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

