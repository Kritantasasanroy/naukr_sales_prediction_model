# Data Quality: the corrupted `Date` column (and how it was recovered)

This is the most important analysis in the project. If the dates are wrong,
*every* downstream model is wrong — so this got solved first, rigorously, and
with a guard that fails loudly if the assumption ever breaks.

## 1. The symptom

`Data.xlsx` has 8,084 rows: `State, Date, Total, Category`. The `Date` column
contains **two physically different types** in the same column:

```
type
str         4859     # e.g. "31-10-2021"
datetime    3225     # e.g. 2019-01-12 00:00:00  (a real Excel date serial)
```

A single column with mixed text/datetime is a red flag for **Excel's
auto-date-conversion** silently rewriting some values.

## 2. The diagnosis

Two clean, separable facts (verified directly on the data):

| Group | Day component | Month component |
|---|---|---|
| **Text** cells (`str`) | always **13–31** | — |
| **Datetime** cells | always **1–12** | always **1–12** |

This is the fingerprint of a **`DD-MM-YYYY` → `MM-DD-YYYY` misparse**:

- The source dates were written as text in **`DD-MM-YYYY`**.
- Excel (US locale) tried to parse each as **`MM-DD-YYYY`**.
- Where the day was **≤ 12**, the value was *ambiguous*, so Excel "helpfully"
  converted it to a real date — **swapping day and month** in the process.
- Where the day was **≥ 13**, no valid `MM-DD` exists, so Excel left it as
  **text** in the original `DD-MM-YYYY` form.

That is exactly the split we observe.

## 3. The recovery rule

```python
def _recover_date(value):
    if isinstance(value, datetime):          # Excel-converted -> undo the swap
        return Timestamp(year=value.year, month=value.day, day=value.month)
    return to_datetime(value, format="%d-%m-%Y")   # text -> genuine DD-MM-YYYY
```

(Implementation: [`src/forecasting/data/loader.py`](../src/forecasting/data/loader.py).)

## 4. The proof it's correct

After applying the rule, the recovered dates **snap to a perfect weekly grid**:

```
Range        : 2019-10-06  →  2023-05-07
Unique dates : 188
Weekday      : ALL 188 fall on a SUNDAY      (dayofweek == 6)
Gaps         : ALL gaps are exactly 7 days
Panel        : 188 weeks × 43 states = 8,084 rows  ==  row count exactly
```

A wrong day/month assumption would scatter the weekdays and the spacing; the
fact that **every** date lands on a Sunday with a uniform 7-day step is strong
evidence the recovery is right. The loader encodes this as a hard assertion:

```python
if weekdays != [6]:
    raise ValueError("Date recovery failed: expected all Sundays ...")
```

So if a future file violates the assumption, the pipeline **stops** instead of
forecasting on garbage timestamps.

## 5. Missing dates / values

The brief asks us to *handle* missing dates and values. After recovery the
panel is, pleasingly, **complete** — every state has all 188 weeks, no nulls,
no duplicates, all `Total > 0`. But a production system must not *assume* that,
so [`preprocess.build_panel`](../src/forecasting/data/preprocess.py):

1. **Reindexes** every state onto the full `W-SUN` grid (`pd.date_range`),
   materialising any missing week as a row.
2. **Imputes** holes deterministically via forward-fill → back-fill, and
3. flags every synthesised cell with an `imputed` boolean so it can be excluded
   from honest error metrics if desired.

Duplicate `(state, date)` pairs, if present, are aggregated by sum; rows with
null state/date/target are dropped with a warning.

## 6. Why this matters for modelling

- The cadence is **weekly**, which reframes the brief's daily "t-1, t-7, t-30"
  lags into weekly terms (1 week, ~4 weeks, plus a 52-week yearly echo).
- All observations are Sundays, so **day-of-week carries no signal** — we encode
  the informative calendar fields instead (month, week-of-year, quarter,
  cyclical sin/cos, holiday-week flag).
- 188 weekly points ≈ 3.6 yearly cycles — enough for Prophet/SARIMA to learn
  yearly seasonality, which is why they dominate model selection.
