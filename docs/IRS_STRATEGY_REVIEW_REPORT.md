# IRS Strategy Review Report (Rule-Based)

Date: 2026-01-27
Scope: Review `docs/IRS_STRATEGY_SPECIFICATION.md` against current rule-based implementation and analysis tooling.

## 1) Codebase Context (IRS-Relevant)
- **Signal core**: `src/strategy/irs_generator.py` (index construction + Z-score + binary signal).
- **Feature injection**: `scripts/build_realistic_ohlc.py` (panel IRS generation for rule-based use).
- **Analyses/audits**: `scripts/audit_multi_asset_irs.py`, `scripts/verify_irs_pnl.py`, `scripts/eda_index_stationarity.py`, `scripts/irs_integrity_post_mortem.py`.
- **Rule-based audit (new)**: `scripts/audit_irs_rule_based.py`.

## 2) Findings (Logical Fallacies & Gaps)
Severity legend: **High / Medium / Low**

1) **LSQ+LOO currently falls back to USD-legs on the filtered dataset** (**High**)
   - The new LSQ+LOO path is present, but on the current filtered dataset it falls back to USD-leg indices (coverage too low), producing *identical* Z-series to baseline.
   - Evidence: `scripts/audit_irs_rule_based.py` outputs Corr(IRS_base, IRS_loo)=1.0 for EURUSD/GBPUSD.
   - Impact: The intended independence gain from LOO is not realized with the current data coverage + staleness policy.

2) **Self-reference remains for non-USD pairs unless LOO is enabled for all** (**Medium**)
   - LOO is only applied to USD pairs by default.
   - Impact: Non-USD crosses still include their own equation in the LSQ solve.

3) **Windowing mismatch persists in older experiments** (**Medium**)
   - Spec defines a 20-day Z-score window. `scripts/verify_irs_pnl.py` still uses a fixed 120-bar window for all timeframes.
   - Impact: Reported 15m/1h results are not aligned with the documented horizon.

4) **XBR impact is not isolated** (**Medium**)
   - Existing audit scripts do not isolate XBR’s incremental contribution.

5) **Stationarity audits are filtered** (**Medium**)
   - Several audits use `TitanTrainer`, which filters news windows and weekends.
   - Impact: Stationarity claims may be optimistic vs. full-market behavior.

6) **Equal-weight basket assumption** (**Low/Medium**)
   - Equal weights may over-emphasize thin or volatile nodes (e.g., XAG, NZD).

7) **“Hard physical limits at |Z| > 3” lacks evidence** (**Low**)
   - FX is heavy-tailed; a 3-sigma cap is not a physical limit.

8) **ML references in the spec are out of scope for rule-based usage** (**Low/Medium**)
   - The spec discusses XGBoost gating, but the current system is rule-based.

## 3) Rule-Based Roadmap (Now + Next)
### Implemented in this update
- **LSQ index mode** to incorporate non-USD cross rates (when coverage allows).
- **LOO option (USD pairs)** to mitigate self-reference where it’s most acute.
- **Absolute gap floor** (`min_gap_bps=25`) for cost-aware filtering.
- **Staleness-limited forward fill** (`IRS_MAX_FFILL_BARS=4`) to avoid long stale anchors.
- **Fallback to USD-legs** when LSQ coverage is insufficient.

### Recommended next experiments
1) **Improve LSQ coverage**: reduce currency set, relax staleness limits, or require fewer nodes to keep LOO viable.
2) **Full LOO** (`loo_scope="all"`) on a subset to quantify independence vs runtime/coverage.
3) **XBR ablation**: G8 vs G8+metals vs G8+metals+XBR, with separate plots.
4) **Unfiltered stationarity**: ADF/KPSS/Hurst on raw (unfiltered) data for stress realism.
5) **Coverage monitoring**: track per-timestamp equation counts and signal coverage drop-off.

## 4) Artifacts
- **New script**: `scripts/audit_irs_rule_based.py`
- **New plots**:
  - `docs/assets/irs/irs_rule_based_eurusd.png`
  - `docs/assets/irs/irs_rule_based_gbpusd.png`

---
End of report.
