
import pandas as pd
import numpy as np
import os
import json
import joblib
from datetime import datetime, timezone
import matplotlib.pyplot as plt
import seaborn as sns
from src.core import titan_config as cfg

class ParallelMRMReporter:
    """
    Titan Parallel Ensemble Reporter - Signal Precision Version (V6)
    Improvements:
    1. Signal Precision (Theoretical Win Rate) vs Execution Precision
    2. Regime & Spread Filtering logic preserved
    3. Yearly Comparison Support
    """
    def __init__(self, report_dir="models/reports_parallel"):
        self.report_dir = report_dir
        os.makedirs(self.report_dir, exist_ok=True)
        
    def generate(self, val_df, models_dict, scalers_dict=None):
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f"Generating Parallel MRM Report: {run_id}")
        
        raw_signals = []
        val_df = val_df.sort_values(['timestamp', 'pair']).reset_index(drop=True)
        
        if 'close' not in val_df.columns and 'mid_close' in val_df.columns:
            val_df['close'] = val_df['mid_close']
            
        for name, model in models_dict.items():
            m_cfg = next((m for m in cfg.MODELS if m['name'] == name), None)
            if not m_cfg: continue
                
            print(f"  Scoring {name}...")
            try:
                feats = model.feature_name_
            except:
                feats = [c for c in val_df.columns if c not in ['timestamp', 'pair', 'open', 'high', 'low', 'close', 'bid', 'ask']]
            
            X = val_df[feats].fillna(0)
            if scalers_dict and name in scalers_dict:
                X_scaled = scalers_dict[name].transform(X)
            else:
                X_scaled = X
                
            probs = model.predict_proba(X_scaled)[:, 1]
            threshold = m_cfg['threshold']
            
            # --- REGIME FILTERS ---
            regime = m_cfg.get('regime', {})
            regime_mask = np.ones(len(val_df), dtype=bool)
            if 'dur_5bps_max' in regime: regime_mask &= (val_df['avg_dur_5bps'] <= regime['dur_5bps_max'])
            if 'dur_5bps_min' in regime: regime_mask &= (val_df['avg_dur_5bps'] >= regime['dur_5bps_min'])
            if 'dur_3bps_max' in regime and 'avg_dur_3bps' in val_df.columns:
                regime_mask &= (val_df['avg_dur_3bps'] <= regime['dur_3bps_max'])
            if 'min_efficiency' in regime and 'efficiency_ratio_30m' in val_df.columns:
                regime_mask &= (val_df['efficiency_ratio_30m'] >= regime['min_efficiency'])
            
            # Final Mask
            mask = (probs >= threshold) & regime_mask
            
            # --- SPREAD FILTERS ---
            max_spread = m_cfg.get('max_spread_pips', 2.0)
            
            sig_indices = np.where(mask)[0]
            for idx in sig_indices:
                row = val_df.iloc[idx]
                pair = row['pair']
                pip_val = 0.01 if 'JPY' in pair else 0.0001
                spread_pips = row.get('avg_spread', 0.0001) / pip_val
                
                if spread_pips <= max_spread:
                    raw_signals.append({
                        'timestamp': row['timestamp'],
                        'pair': pair,
                        'model': name,
                        'prob': probs[idx],
                        'tp': m_cfg['tp_bps'],
                        'sl': m_cfg['sl_bps'],
                        'price': row['close'],
                        'dur_5': row.get('avg_dur_5bps', -1),
                        'dur_3': row.get('avg_dur_3bps', -1)
                    })
        
        # 1. Simulate Theoretical Outcomes (Signal Precision)
        print(f"Auditing {len(raw_signals)} raw signals for theoretical outcomes...")
        all_scored_signals = self._score_outcomes(raw_signals, val_df)
        
        # 2. Simulate Portfolio Execution (Concurrency/Stacking)
        print("Applying Portfolio Execution (Concurrency)...")
        executed_trades = self._apply_concurrency(all_scored_signals)
        
        # 3. Calculate Metrics
        print("Generating Final Comparison...")
        result_pkg = {
            'summary': self._build_summary(all_scored_signals, executed_trades),
            'model_stats': self._calc_comparative_stats(all_scored_signals, executed_trades),
            'equity': self._build_drawdown_analysis(executed_trades),
            'monthly': self._build_monthly_breakdown(executed_trades),
            'pair': self._build_pair_breakdown(executed_trades)
        }
        
        path = self._write_report(run_id, result_pkg)
        return path

    def _score_outcomes(self, signals, val_df):
        # Sort and Index for speed
        vals = val_df.sort_values(['pair', 'timestamp'])
        pair_dfs = {p: df.reset_index(drop=True) for p, df in vals.groupby('pair')}
        pair_indices = {p: pd.Series(df.index, index=df['timestamp']).sort_index() for p, df in pair_dfs.items()}

        results = []
        for cand in signals:
            p, ts = cand['pair'], cand['timestamp']
            if p not in pair_dfs: continue
            pdf, ts_idx = pair_dfs[p], pair_indices[p]
            if ts not in ts_idx: continue
            
            start_loc = ts_idx[ts]
            subset = pdf.iloc[start_loc:start_loc+48]
            if len(subset) == 0: continue
            
            entry = subset.iloc[0]['close']
            tp_price = entry * (1 + cand['tp']/10000)
            sl_price = entry * (1 - cand['sl']/10000)
            
            status, pnl, exit_ts = 'TIMEOUT', 0, subset.iloc[-1]['timestamp']
            for _, row in subset.iloc[1:].iterrows():
                h, l = row['high'], row['low']
                if l <= sl_price: status, pnl, exit_ts = 'LOSS', -cand['sl'], row['timestamp']; break
                if h >= tp_price: status, pnl, exit_ts = 'WIN', cand['tp'], row['timestamp']; break
            
            if status == 'TIMEOUT': pnl = (subset.iloc[-1]['close'] / entry - 1) * 10000
                
            cand.update({'result': status, 'gross_pnl_bps': pnl, 'sim_exit_time': exit_ts})
            results.append(cand)
        return results

    def _apply_concurrency(self, scored_signals):
        # Strict One-Trade-Per-Model-Per-Pair
        scored_signals.sort(key=lambda x: x['timestamp'])
        executed = []
        avail_map = {}
        for s in scored_signals:
            key = (s['pair'], s['model'])
            if key in avail_map and s['timestamp'] < avail_map[key]: continue
            
            s['net_pnl'] = s['gross_pnl_bps'] - 0.5 # Commission
            executed.append(s)
            avail_map[key] = s['sim_exit_time']
        return executed

    # --- ANALYTICS ---
    def _build_summary(self, signals, executed):
        sig_wr = sum(1 for s in signals if s['result']=='WIN') / len(signals) if signals else 0
        exe_wr = sum(1 for e in executed if e['result']=='WIN') / len(executed) if executed else 0
        return f"""
*   **SIGNAL PRECISION (Theory)**: **{sig_wr:.1%}** ({len(signals)} signals)
*   **PORTFOLIO PRECISION (Execution)**: **{exe_wr:.1%}** ({len(executed)} trades)
*   **Portfolio Net PnL**: **{sum(e['net_pnl'] for e in executed):,.0f} BPS**
"""

    def _calc_comparative_stats(self, signals, executed):
        # Group by model
        sig_df = pd.DataFrame(signals)
        exe_df = pd.DataFrame(executed)
        
        s_stats = sig_df.groupby('model').agg({'result': lambda x: (x=='WIN').mean(), 'pair': 'count'}).rename(columns={'result': 'Signal_WR', 'pair': 'Signals'})
        e_stats = exe_df.groupby('model').agg({'result': lambda x: (x=='WIN').mean(), 'pair': 'count'}).rename(columns={'result': 'Portfolio_WR', 'pair': 'Trades'})
        
        combined = s_stats.join(e_stats)
        return combined.to_markdown()

    def _build_drawdown_analysis(self, trades):
        if not trades: return "N/A"
        trades_sorted = sorted(trades, key=lambda x: x['sim_exit_time'])
        equity, peak, max_dd = 0, 0, 0
        for t in trades_sorted:
            equity += t['net_pnl']
            if equity > peak: peak = equity
            dd = peak - equity
            if dd > max_dd: max_dd = dd
        return f"*   **Max Drawdown**: {max_dd:,.1f} BPS\n*   **Recovery Factor**: {equity/max_dd if max_dd>0 else 0:.2f}"

    def _build_monthly_breakdown(self, trades):
        if not trades: return "N/A"
        df = pd.DataFrame(trades)
        df['month'] = df['timestamp'].dt.strftime('%Y-%m')
        m = df.groupby('month').agg({'net_pnl': 'sum', 'result': lambda x: (x=='WIN').mean(), 'pair': 'count'})
        return m.rename(columns={'net_pnl': 'NetPnL', 'result': 'WinRate', 'pair': 'Trades'}).to_markdown()

    def _build_pair_breakdown(self, trades):
        if not trades: return "N/A"
        df = pd.DataFrame(trades)
        p = df.groupby('pair').agg({'net_pnl': 'sum', 'result': lambda x: (x=='WIN').mean(), 'pair': 'count'})
        return p.sort_values('net_pnl', ascending=False).to_markdown()

    def _write_report(self, run_id, pkg):
        md = f"""# Titan Parallel Ensemble Report (V6 - The Precision Audit)
**Run ID**: {run_id}

## 1. Executive Summary: The Execution Gap
{pkg['summary']}
> [!NOTE]
> **Signal Precision** measures the Accuracy of the model in isolation (Assessment style).
> **Portfolio Precision** measures the actual Win Rate after accounting for trade overlap and risk limits.

## 2. Comparative Model Stats
{pkg['model_stats']}

## 3. Equity & Drawdown
{pkg['equity']}

## 4. Monthly Execution
{pkg['monthly']}

## 5. Pair Performance
{pkg['pair']}

---
**Strategy Details**:
- **Concurrency**: One active trade per model per pair (Strict).
- **Regimes**: Verified per Blueprint.
- **Costs**: 0.5 BPS Commission.
"""
        path = os.path.join(self.report_dir, f"Parallel_MRM_{run_id}.md")
        with open(path, 'w') as f: f.write(md)
        return path
