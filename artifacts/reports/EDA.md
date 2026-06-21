# Exploratory Data Analysis

- **Rows**: 8,084  
- **States**: 43  
- **Categories**: Beverages  
- **Date range**: 2019-10-06 → 2023-05-07 (188 weekly observations)  
- **Cadence**: weekly, Sunday-anchored (`W-SUN`)  
- **Missing weeks imputed**: 0  
- **Target (Total) range**: 9,732,839 → 985,374,559

## Key observations

1. The raw `Date` column was corrupted by Excel (day/month swap on values with day ≤ 12). After recovery, the series is a clean weekly grid — see `docs/DATA_QUALITY.md`.
2. Strong upward **trend** plus a repeating intra-year **seasonal** pattern (see `04_seasonality_month.png`), which motivates the seasonal models (SARIMA m=52, Prophet yearly) and 52-week lags.
3. State magnitudes span ~2 orders of magnitude, so we select models by **sMAPE** (scale-free) and standardise per state for the LSTM.

## Figures

| File | Description |
|------|-------------|
| `plots/01_total_trend.png` | Aggregate weekly sales over time |
| `plots/02_top_states.png` | Largest states by cumulative sales |
| `plots/03_example_states.png` | Per-state series (4 largest) |
| `plots/04_seasonality_month.png` | Month-of-year seasonal profile |