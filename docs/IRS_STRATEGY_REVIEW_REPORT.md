# IRS Strategy Specification Review Report (Rule-Based)

Date: 2026-01-29
Scope: Re-validate `docs/IRS_STRATEGY_SPECIFICATION.md` against current rule-based implementation and rerun the core audits/visuals.

## 1) Reruns Executed
- `scripts/audit_irs_rule_based.py`
- `scripts/audit_irs_residual_alpha.py`
- `scripts/audit_hifi_irs_v2_parity.py`
- `scripts/visualize_irs_theory.py`
- `scripts/eda_index_stationarity.py`
- `scripts/viz_entry_latency_decay.py`
- `scripts/audit_multi_asset_irs.py`
- `scripts/audit_irs_energy_ablation.py`
- `scripts/report_irs_coverage.py`

## 2) Findings (Truthfulness / Relevance Gaps)
Severity legend: **High / Medium / Low**

1) **Index construction described as G8 geometric mean** (**High**)
   - Spec described a G8 geometric-mean anchor. Current implementation uses **LSQ in log space** across the G11 basket with USD anchoring, then a geometric mean on implied cross rates. Spec updated accordingly.

2) **Fail-soft/nanmean behavior no longer matches code** (**High**)
   - Spec claimed a loose `nanmean` fail-soft mechanism. Actual generator enforces a **strict common-data mask** (intersection) with coverage thresholds and optional fallback to USD legs. Spec updated accordingly.

3) **ML/XGBoost section is inaccurate** (**Medium**)
   - Spec referenced XGBoost gating and ML win-rate boosts. Current system is **rule-based**; ML training (LightGBM/CatBoost) exists but is not active in IRS. Section replaced with an “Execution Model” description.

4) **Performance/consensus claims are outdated** (**High**)
   - V3 production-parity audit (15m, 2024–2026 OOS) with production-safe filters (news + weekend entry blocks) shows:
     - Both agree: 68.35% accuracy but **negative net** (-1,284.8 BPS).
     - USD-only: negative (-2,691.0 BPS).
     - LSQ-only: **positive net** (+4.86 BPS/trade).
   - Spec updated to reflect these results.

5) **Energy/metals uplift claim is not supported** (**High**)
   - Energy ablation (EURGBP, 2018–2026, 1H) shows **all variants negative**:
     - Fiat: -3,685.85 BPS
     - Metals: -3,908.61 BPS
     - Metals+Energy: -3,620.03 BPS
   - Spec now documents this result without claiming broad uplift.

6) **Coverage reporting missing** (**Medium**)
   - Added a coverage report: strict intersection across `pair_map` inputs is **83.1%** on 15m realistic OHLC (2018–2026). Spec now references the report/plots.

7) **Stationarity numbers were stale** (**Medium**)
   - Updated ADF/Hurst/KPSS and half-life (503.8 days) based on the 2018–2026 rerun.

8) **Figure references were stale** (**Medium**)
   - Replaced older, non-reproducible figure references with regenerated plots.

9) **LSQ NaN warnings** (**Low**)
   - Re-runs surface repeated `Mean of empty slice` warnings in LSQ index construction. This is consistent with strict intersection/coverage gaps; coverage plots now make this visible.

## 3) Updates Applied to the Spec
- Reframed IRS as **G11 LSQ-based** with USD anchor and optional LOO.
- Added production settings (LSQ, `loo_scope="usd_only"`, 25 BPS gap floor, ffill limit).
- Added production-safe filtering (news/weekend entry gates) used in the V3 audit.
- Replaced outdated ML/XGBoost section with rule-based execution summary.
- Updated stationarity metrics and half-life.
- Replaced outdated performance and consensus claims with **V3 production-parity audit** results.
- Added energy ablation results and coverage report references.
- Updated visual references to plots that are reproducible from current scripts.

## 4) Updated/Regenerated Artifacts
- `docs/assets/irs/oscillator_validation.png`
- `docs/assets/irs/gap_distribution.png`
- `docs/assets/irs/snapback_event.png`
- `docs/assets/irs/stationarity_audit.png`
- `docs/assets/irs/multi_pair_latency_audit.png`
- `docs/assets/irs/irs_rule_based_eurusd.png`
- `docs/assets/irs/irs_rule_based_gbpusd.png`
- `docs/assets/irs/irs_residual_scatter_eurusd.png`
- `docs/assets/irs/irs_residual_accuracy_summary.png`
- `docs/assets/irs/irs_energy_comparison.png`
- `docs/assets/irs/irs_coverage_pairs.png`
- `docs/assets/irs/irs_coverage_equation_count.png`
- `docs/irs_energy_ablation_summary.csv`
- `docs/irs_coverage_summary.csv`

---
End of report.
