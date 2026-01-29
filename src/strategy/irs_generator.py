
import numpy as np
import pandas as pd
import polars as pl
from typing import Dict, List, Optional, Tuple
import os

class IRSGenerator:
    """
    Index-Relative Strength (IRS) Signal Generator.
    Computes synthetic currency indices and identifies structural gaps for mean-reversion trading.
    """
    
    def __init__(
        self,
        z_window_days: float = 20.0,
        z_window_bars: Optional[int] = None,
        z_global_scale: Optional[float] = None,
        timeframe_hours: float = 4.0,
        index_mode: str = "usd_legs",
        loo_scope: str = "none",
        min_gap_bps: float = 0.0,
        min_std: float = 1e-9,
        fallback_to_usd_legs: bool = True,
        min_index_coverage: float = 0.2,
        enforce_common_data: bool = True,
        coverage_warn: float = 0.4,
        threshold_mode: str = "fixed",
        target_tail_pct: float = 4.55,
        threshold_window_bars: Optional[int] = None,
    ):
        if z_window_bars is not None:
            self.z_window = max(1, int(z_window_bars))
        else:
            self.z_window = int((z_window_days * 24) / timeframe_hours)
        self.z_global_scale = z_global_scale
        self.tf_hours = timeframe_hours
        self.index_mode = index_mode
        self.loo_scope = loo_scope
        self.min_gap_bps = min_gap_bps
        self.min_std = min_std
        self.fallback_to_usd_legs = fallback_to_usd_legs
        self.min_index_coverage = min_index_coverage
        self.enforce_common_data = enforce_common_data
        self.coverage_warn = coverage_warn
        self.threshold_mode = threshold_mode
        self.target_tail_pct = target_tail_pct
        self.threshold_window_bars = threshold_window_bars
        self.currencies = ['USD', 'EUR', 'GBP', 'JPY', 'AUD', 'CAD', 'CHF', 'NZD', 'XAU', 'XAG', 'XBR']
        self.pair_map = {
            'EURUSD': ('EUR', 'USD'),
            'GBPUSD': ('GBP', 'USD'),
            'USDJPY': ('USD', 'JPY'),
            'AUDUSD': ('AUD', 'USD'),
            'USDCAD': ('USD', 'CAD'),
            'USDCHF': ('USD', 'CHF'),
            'NZDUSD': ('NZD', 'USD'),
            'EURGBP': ('EUR', 'GBP'),
            'EURJPY': ('EUR', 'JPY'),
            'GBPJPY': ('GBP', 'JPY'),
            'EURAUD': ('EUR', 'AUD'),
            'EURCAD': ('EUR', 'CAD'),
            'AUDJPY': ('AUD', 'JPY'),
            'GBPCAD': ('GBP', 'CAD'),
            'XAUUSD': ('XAU', 'USD'),
            'XAGUSD': ('XAG', 'USD'),
            'XBRUSD': ('XBR', 'USD')
        }

    def _validate_pair_coverage(self, prices_df: pd.DataFrame, pairs: List[str]) -> None:
        if not pairs:
            return
        coverage = prices_df[pairs].notna().mean()
        zero_pairs = coverage[coverage == 0.0].index.tolist()
        if zero_pairs:
            raise ValueError(f"IRS input has zero coverage for pairs: {zero_pairs}")
        low_pairs = coverage[(coverage > 0.0) & (coverage < self.coverage_warn)].index.tolist()
        if low_pairs:
            print(f"[IRS WARNING] Low coverage pairs (<{self.coverage_warn:.0%}): {low_pairs}")

    def _apply_common_mask(self, prices_df: pd.DataFrame, required_pairs: List[str]) -> pd.DataFrame:
        if not self.enforce_common_data or not required_pairs:
            return prices_df
        mask = prices_df[required_pairs].notna().all(axis=1)
        return prices_df.where(mask)

    def _parse_pair(self, pair: str) -> Optional[Tuple[str, str]]:
        if pair in self.pair_map:
            return self.pair_map[pair]
        if len(pair) == 6:
            base, quote = pair[:3], pair[3:]
            if base in self.currencies and quote in self.currencies:
                return base, quote
        return None

    def _compute_units_usd_legs(self, prices_df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute currency units in USD terms using direct USD legs.
        """
        usd_pairs = [
            p for p in [
                'EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCAD',
                'USDCHF', 'NZDUSD', 'XAUUSD', 'XBRUSD'
            ] if p in prices_df.columns
        ]
        prices_df = self._apply_common_mask(prices_df, usd_pairs)
        # 1. Normalize all to USD units
        units = pd.DataFrame(index=prices_df.index)
        units['USD'] = 1.0
        
        # Populate direct and indirect USD links
        if 'EURUSD' in prices_df.columns: units['EUR'] = prices_df['EURUSD']
        if 'GBPUSD' in prices_df.columns: units['GBP'] = prices_df['GBPUSD']
        if 'USDJPY' in prices_df.columns: units['JPY'] = 1.0 / prices_df['USDJPY']
        if 'AUDUSD' in prices_df.columns: units['AUD'] = prices_df['AUDUSD']
        if 'USDCAD' in prices_df.columns: units['CAD'] = 1.0 / prices_df['USDCAD']
        if 'USDCHF' in prices_df.columns: units['CHF'] = 1.0 / prices_df['USDCHF']
        if 'NZDUSD' in prices_df.columns: units['NZD'] = prices_df['NZDUSD']
        if 'XAUUSD' in prices_df.columns: units['XAU'] = prices_df['XAUUSD']
        if 'XAGUSD' in prices_df.columns: units['XAG'] = prices_df['XAGUSD']
        if 'XBRUSD' in prices_df.columns: units['XBR'] = prices_df['XBRUSD']

        return units

    def _compute_units_lsq(
        self,
        prices_df: pd.DataFrame,
        exclude_pair: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Solve for currency units in log space using all available pairs (least squares).
        Optionally exclude a target pair to reduce self-reference.
        """
        equations = []
        pair_cols = []
        active_curs = set()

        for pair in prices_df.columns:
            parsed = self._parse_pair(pair)
            if not parsed:
                continue
            if exclude_pair and pair == exclude_pair:
                continue
            base, quote = parsed
            equations.append((base, quote))
            pair_cols.append(pair)
            active_curs.add(base)
            active_curs.add(quote)

        prices_df = self._apply_common_mask(prices_df, pair_cols)

        if not equations:
            return pd.DataFrame(index=prices_df.index), []

        active_curs = sorted([c for c in self.currencies if c in active_curs])
        if not active_curs:
            return pd.DataFrame(index=prices_df.index), []

        anchor = 'USD' if 'USD' in active_curs else active_curs[0]
        unknowns = [c for c in active_curs if c != anchor]
        if not unknowns:
            units = pd.DataFrame(index=prices_df.index)
            units[anchor] = 1.0
            return units, active_curs

        idx_map = {c: i for i, c in enumerate(unknowns)}
        m = len(equations)
        n = len(unknowns)
        A = np.zeros((m, n), dtype=float)

        for i, (base, quote) in enumerate(equations):
            if base != anchor:
                A[i, idx_map[base]] = 1.0
            if quote != anchor:
                A[i, idx_map[quote]] = -1.0

        prices = prices_df[pair_cols].to_numpy(dtype=float)
        log_prices = np.log(prices, where=np.isfinite(prices), out=np.full_like(prices, np.nan))

        units = pd.DataFrame(index=prices_df.index)
        for c in active_curs:
            units[c] = np.nan
        units[anchor] = 1.0

        if self.enforce_common_data:
            full_mask = np.isfinite(log_prices).all(axis=1)
            if full_mask.any():
                try:
                    A_pinv = np.linalg.pinv(A)
                    b_full = log_prices[full_mask].T
                    x_full = A_pinv @ b_full
                    for c, idx in idx_map.items():
                        units.loc[full_mask, c] = np.exp(x_full[idx])
                except np.linalg.LinAlgError:
                    pass
        else:
            for t in range(log_prices.shape[0]):
                row = log_prices[t]
                mask = np.isfinite(row)
                if mask.sum() < n:
                    continue
                A_t = A[mask]
                b_t = row[mask]
                try:
                    x, _, rank, _ = np.linalg.lstsq(A_t, b_t, rcond=None)
                except np.linalg.LinAlgError:
                    continue
                if rank < n:
                    continue
                for c, idx in idx_map.items():
                    units.at[units.index[t], c] = float(np.exp(x[idx]))

        return units, active_curs

    def _compute_indices_from_units(self, units: pd.DataFrame, active_curs: List[str]) -> pd.DataFrame:
        indices = pd.DataFrame(index=units.index)

        for c1 in active_curs:
            log_cross_rates = []
            for c2 in active_curs:
                if c1 == c2:
                    continue
                rate = units[c1] / units[c2]
                log_cross_rates.append(np.log(rate))

            rates_matrix = np.array([r.values for r in log_cross_rates])
            mean_log = np.nanmean(rates_matrix, axis=0)
            indices[f"{c1}_INDEX"] = np.exp(mean_log)

        return indices

    def compute_indices(self, prices_df: pd.DataFrame, exclude_pair: Optional[str] = None) -> pd.DataFrame:
        """
        Given a DataFrame indexed by timestamp with currency pairs as columns,
        computes synthetic geometric indices for all major currencies.
        """
        if self.index_mode == "lsq":
            units, active_curs = self._compute_units_lsq(prices_df, exclude_pair=exclude_pair)
            if not active_curs:
                return pd.DataFrame(index=prices_df.index)
            return self._compute_indices_from_units(units, active_curs)

        units = self._compute_units_usd_legs(prices_df)
        # Ensure we only use currencies that have data
        active_curs = [c for c in self.currencies if c in units.columns]
        return self._compute_indices_from_units(units, active_curs)

    def generate_signals(self, prices_df: pd.DataFrame, threshold: float = 2.0) -> pd.DataFrame:
        """
        Generates Z-Score divergence signals for a set of target pairs.
        Returns a DataFrame of Z-scores.
        """
        base_indices = None
        indices_cache = {}
        fallback_indices = None
        signals = pd.DataFrame(index=prices_df.index)
        
        # Determine targets dynamically (Any pair we can map)
        potential_targets = [p for p in prices_df.columns if p in self.pair_map]
        self._validate_pair_coverage(prices_df, potential_targets)
        
        for pair in potential_targets:
            base, quote = self.pair_map[pair]

            use_loo = False
            if self.index_mode == "lsq":
                if self.loo_scope == "all":
                    use_loo = True
                elif self.loo_scope == "usd_only" and ("USD" in (base, quote)):
                    use_loo = True

            if use_loo:
                if pair not in indices_cache:
                    indices_cache[pair] = self.compute_indices(prices_df, exclude_pair=pair)
                indices = indices_cache[pair]
            else:
                if base_indices is None:
                    base_indices = self.compute_indices(prices_df)
                indices = base_indices

            if self.index_mode == "lsq" and self.fallback_to_usd_legs:
                need_fallback = False
                base_idx_col = f"{base}_INDEX"
                quote_idx_col = f"{quote}_INDEX"
                if base_idx_col not in indices or quote_idx_col not in indices:
                    need_fallback = True
                else:
                    base_cov = indices[base_idx_col].notna().mean()
                    quote_cov = indices[quote_idx_col].notna().mean()
                    if (base_cov < self.min_index_coverage) or (quote_cov < self.min_index_coverage):
                        need_fallback = True

                if need_fallback:
                    if fallback_indices is None:
                        units_fb = self._compute_units_usd_legs(prices_df)
                        active_fb = [c for c in self.currencies if c in units_fb.columns]
                        fallback_indices = self._compute_indices_from_units(units_fb, active_fb)
                    indices = fallback_indices
            
            # Skip if we couldn't build indices for base or quote
            if f"{base}_INDEX" not in indices or f"{quote}_INDEX" not in indices:
                continue
                
            market_price = prices_df[pair]
            theory_price = indices[f"{base}_INDEX"] / indices[f"{quote}_INDEX"]
            
            # Gap = ln(Market) - ln(Theory)
            gap = np.log(market_price) - np.log(theory_price)
            gap_bps = gap * 10000.0
            
            # De-mean with long-term rolling window to handle structural drift
            # (In production, we would use pre-computed means or very long windows)
            # Use min_periods to handle gaps in 15m data
            rolling_mean = gap.rolling(window=self.z_window, min_periods=self.z_window // 4).mean()
            rolling_std = gap.rolling(window=self.z_window, min_periods=self.z_window // 4).std()
            rolling_std = rolling_std.mask(rolling_std.abs() < self.min_std)
            
            z_score = (gap - rolling_mean) / rolling_std
            if self.z_global_scale is not None and self.z_global_scale > 0:
                z_score = z_score / self.z_global_scale
            signals[f"{pair}_Z"] = z_score
            signals[f"{pair}_GAP_BPS"] = gap_bps
            
            # Binary Signal
            signals[f"{pair}_SIGNAL"] = 0
            if self.min_gap_bps > 0:
                valid_gap = gap_bps.abs() >= self.min_gap_bps
            else:
                valid_gap = pd.Series(True, index=gap_bps.index)
            if self.threshold_mode == "target_tail":
                window = self.threshold_window_bars or self.z_window
                minp = max(1, window // 4)
                abs_z = z_score.abs()
                q = 1.0 - (self.target_tail_pct / 100.0)
                thr = abs_z.rolling(window=window, min_periods=minp).quantile(q).shift(1)
                thr = thr.fillna(threshold)
            else:
                thr = threshold
            signals.loc[(z_score > thr) & valid_gap, f"{pair}_SIGNAL"] = -1 # Sell (Overvalued)
            signals.loc[(z_score < -thr) & valid_gap, f"{pair}_SIGNAL"] = 1 # Buy (Undervalued)

        return signals

if __name__ == "__main__":
    # Self-test using historical data
    from src.forge.train import TitanTrainer
    
    print("Self-Testing IRSGenerator...")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    df_pivoted = df.select(["timestamp", "pair", "close"])
    df_4h = df_pivoted.group_by_dynamic("timestamp", every="4h", group_by="pair").agg(pl.col("close").last())
    pdf = df_4h.pivot(index="timestamp", on="pair", values="close").to_pandas()
    pdf = pdf.set_index("timestamp").sort_index().ffill().dropna()
    
    gen = IRSGenerator()
    sigs = gen.generate_signals(pdf)
    
    print("\nProduction Signal Sample (EURGBP):")
    print(sigs[['EURGBP_Z', 'EURGBP_SIGNAL']].tail(10))
    
    # Verify non-zero signals
    sig_count = (sigs['EURGBP_SIGNAL'] != 0).sum()
    print(f"\nTotal EURGBP Signals Generated: {sig_count}")
    
    if sig_count > 0:
        print("IRSGenerator: SUCCESS (Signals generated)")
    else:
        print("IRSGenerator: FAILED (No signals)")
