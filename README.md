# Mechanical-Contractor Revenue Forecast, with a capacity & profit read

A reproducible forecasting project for a fictional 3-branch mechanical
contractor, **Summit Mechanical Services** (HVAC + plumbing). It builds a
two-quarter (26-week) revenue forecast, but the value is in what surrounds it:
an honest **backtest**, a **staffing/capacity call**, and a **branch/division
profit read** that a P&L hides.

> Find the signal. Trust the number you report. [Grey Matter Analytics](https://greymatteranalytics.io)

![Forecast chart](outputs/forecast.png)

## Results

**Backtest** on a 26-week hold-out the model never saw:

| Method | MAPE | RMSE |
|---|---:|---:|
| **This model** (trend + two-peak Fourier seasonality + weather term) | **4.5%** | ~$65k |
| Seasonal-naive (same week last year) | 14.4% | ~$207k |

**≈3.2× more accurate** than the baseline. The naive method is genuinely bad
here: a contractor's revenue swings hard with the seasons and the weather, which
is exactly why showing the validated error matters.

**Two-quarter forecast:** ~**$35.4M** across the three branches.

**Capacity call:** the forecast's peak week (~$1.45M) needs **~77 field techs
against a crew of 63**, about **14 techs short**, or **~$264k/week of demand you
can't staff** unless overtime or hiring is planned now. *That* is the line worth
more than the chart.

**Profit read (the P&L can't see it):**

- The **smallest branch (East) runs the best gross margin (36.9%)** and the
  highest revenue per tech. Your smallest shop is your most efficient.
- **Plumbing out-earns HVAC per dollar**: 37.0% vs 32.5% gross margin, even
  though HVAC is the larger line.

## Method

Company weekly revenue is modelled in log space as a linear trend + annual
seasonality (Fourier, 3 harmonics, where the 2nd harmonic captures **both** the summer
cooling peak and the winter heating peak) + a **known weather-event term** so heat
waves and cold snaps don't distort the underlying pattern.

The weather term is why the model beats the naive baseline so decisively: weather
events land on different weeks each year, so "same week last year" mis-times them
every time, while the model has them as a feature. Future weather is unknown, so
the forward forecast carries it in the **prediction interval** rather than
pretending to know it.

Workflow: **backtest** (train on all but the last 26 weeks, score vs actuals and
the naive baseline) → **refit** on the full history → **forecast** two quarters
with an interval sized from real residuals → **decisions** (capacity + profit).

## Run it

```bash
pip install -r requirements.txt
python generate_data.py    # writes data/ (company weekly + branch x division)
python forecast.py         # writes outputs/ (metrics, forecast, capacity, tables, chart)
```

Or open [`notebooks/mechanical_forecast_walkthrough.ipynb`](notebooks/mechanical_forecast_walkthrough.ipynb).

## Repo layout

```
generate_data.py   synthetic, seeded data generator (documented DGP)
forecast.py        model + backtest + forecast + capacity + branch/division read
data/              weekly_company.csv, branch_division.csv
outputs/           backtest_metrics.csv, forecast_26wk.csv,
                   branch_comparison.csv, division_margin.csv, forecast.png
notebooks/         walkthrough notebook
```

## A note on the data

Everything here is **fictional and clearly labelled**. "Summit Mechanical" is not
a real company; the data comes from a documented process in `generate_data.py`.
In a real pilot the same pipeline runs on a contractor's ServiceTitan /
accounting export. The model code doesn't change, only the input.

---
Built by **Devan-Sunshine Grey, DPS**, Grey Matter Analytics ·
[greymatteranalytics.io](https://greymatteranalytics.io)
