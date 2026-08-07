"""
Validated 26-week (two-quarter) revenue forecast + capacity and profit read for
the fictional 3-branch contractor "Summit Mechanical Services".

Discipline demonstrated:
  1. Fit a transparent model (trend + two-peak Fourier seasonality + a known
     weather-event term).
  2. BACKTEST on 26 weeks it never saw, scored against the naive
     "same week last year" baseline.
  3. Refit, forecast two quarters forward with an interval.
  4. Turn the forecast into decisions: a staffing/capacity call and a
     branch/division profit read that a P&L hides.

Run:  python forecast.py
"""
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

WEEKS_PER_YEAR = 52.1775
N_HARMONICS = 3
HOLDOUT = 26
HORIZON = 26
CREW = 63                       # current field technicians

INK, RUST, AMBER, STONE, PAPER = "#201F1D", "#C15B3C", "#E8A33D", "#8C877F", "#F7F5F1"


def design_matrix(week_index, weather):
    week_index = np.asarray(week_index, float)
    cols = [np.ones_like(week_index), week_index]
    for k in range(1, N_HARMONICS + 1):
        ang = 2 * np.pi * k * week_index / WEEKS_PER_YEAR
        cols.append(np.sin(ang)); cols.append(np.cos(ang))
    cols.append(np.asarray(weather, float))
    return np.column_stack(cols)


def fit(X, y):
    beta, *_ = np.linalg.lstsq(X, np.log(y), rcond=None)
    return beta

def predict(X, beta): return np.exp(X @ beta)
def mape(a, p): return float(np.mean(np.abs((a - p) / a)) * 100)
def rmse(a, p): return float(np.sqrt(np.mean((a - p) ** 2)))


def backtest_and_forecast(comp):
    y = comp.revenue.values; wk = comp.week_index.values
    wx = comp.weather_intensity.values; n = len(comp)
    tr, te = slice(0, n - HOLDOUT), slice(n - HOLDOUT, n)
    beta_bt = fit(design_matrix(wk[tr], wx[tr]), y[tr])
    pred_bt = predict(design_matrix(wk[te], wx[te]), beta_bt)
    naive_bt = np.array([y[i - 52] for i in range(n - HOLDOUT, n)])

    beta = fit(design_matrix(wk, wx), y)
    resid = np.log(y) - np.log(predict(design_matrix(wk, wx), beta))
    sigma = resid.std(ddof=len(beta))
    fwk = np.arange(n, n + HORIZON)
    fweather = np.zeros(HORIZON)          # future weather unknown -> interval carries it
    fmean = predict(design_matrix(fwk, fweather), beta)
    widen = np.sqrt(1 + np.arange(1, HORIZON + 1) / HORIZON)
    lo, hi = fmean * np.exp(-1.96 * sigma * widen), fmean * np.exp(1.96 * sigma * widen)
    return dict(te=te, pred_bt=pred_bt, naive_bt=naive_bt, y=y,
                m_mape=mape(y[te], pred_bt), n_mape=mape(y[te], naive_bt),
                m_rmse=rmse(y[te], pred_bt), n_rmse=rmse(y[te], naive_bt),
                fmean=fmean, lo=lo, hi=hi, fwk=fwk)


def capacity_call(comp, fmean):
    rev_per_tech = comp.revenue.tail(52).mean() / CREW       # $/tech/week
    peak = fmean.max()
    needed = int(np.ceil(peak / rev_per_tech))
    unstaffed = max(needed - CREW, 0) * rev_per_tech
    return dict(rev_per_tech=rev_per_tech, peak=peak, needed=needed,
                gap=needed - CREW, unstaffed=unstaffed)


def branch_table(bd):
    last = bd[bd.week_index >= bd.week_index.max() - 51]
    g = last.groupby("branch").agg(revenue=("revenue", "sum"),
                                   gross_profit=("gross_profit", "sum")).reset_index()
    g["gross_margin_%"] = (g.gross_profit / g.revenue * 100).round(1)
    techs = {"West": 30, "Central": 22, "East": 11}
    g["techs"] = g.branch.map(techs)
    g["rev_per_tech_wk"] = (g.revenue / 52 / g.techs).round(0)
    return g.sort_values("gross_margin_%", ascending=False).reset_index(drop=True)


def division_table(bd):
    last = bd[bd.week_index >= bd.week_index.max() - 51]
    g = last.groupby("division").agg(revenue=("revenue", "sum"),
                                     gross_profit=("gross_profit", "sum")).reset_index()
    g["gross_margin_%"] = (g.gross_profit / g.revenue * 100).round(1)
    return g.sort_values("gross_margin_%", ascending=False).reset_index(drop=True)


def main():
    matplotlib.use("Agg")
    comp = pd.read_csv("data/weekly_company.csv", parse_dates=["week_start"])
    bd = pd.read_csv("data/branch_division.csv", parse_dates=["week_start"])
    r = backtest_and_forecast(comp)
    cap = capacity_call(comp, r["fmean"])
    bt = branch_table(bd); dt = division_table(bd)

    pd.DataFrame({"metric": ["MAPE_%", "RMSE_$"],
                  "model": [round(r["m_mape"], 2), round(r["m_rmse"], 0)],
                  "seasonal_naive": [round(r["n_mape"], 2), round(r["n_rmse"], 0)]}
                 ).to_csv("outputs/backtest_metrics.csv", index=False)
    bt.to_csv("outputs/branch_comparison.csv", index=False)
    dt.to_csv("outputs/division_margin.csv", index=False)

    fstart = comp.week_start.iloc[-1]
    pd.DataFrame({"week_start": [fstart + pd.Timedelta(weeks=i + 1) for i in range(HORIZON)],
                  "forecast_revenue": r["fmean"].round(2),
                  "lo_95": r["lo"].round(2), "hi_95": r["hi"].round(2)}
                 ).to_csv("outputs/forecast_26wk.csv", index=False)

    plot_chart(comp, r)

    print("=" * 64)
    print("BACKTEST (26 held-out weeks)")
    print(f"  model           MAPE {r['m_mape']:5.2f}%   RMSE ${r['m_rmse']:,.0f}")
    print(f"  seasonal-naive  MAPE {r['n_mape']:5.2f}%   RMSE ${r['n_rmse']:,.0f}")
    print(f"  -> {r['n_mape']/r['m_mape']:.1f}x more accurate")
    print("-" * 64)
    print(f"FORECAST (next {HORIZON} weeks): ${r['fmean'].sum():,.0f}")
    print("-" * 64)
    print(f"CAPACITY: peak week ${cap['peak']:,.0f} needs ~{cap['needed']} techs "
          f"vs {CREW} on staff (gap {cap['gap']}); ~${cap['unstaffed']:,.0f}/wk unstaffed")
    print("-" * 64)
    print("BRANCH (trailing 52wk):")
    print(bt.to_string(index=False))
    print("DIVISION (trailing 52wk):")
    print(dt.to_string(index=False))
    print("=" * 64)


def plot_chart(comp, r):
    plt.rcParams.update({"figure.facecolor": PAPER, "axes.facecolor": PAPER})
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=150)
    d = comp.week_start; te = r["te"]
    fc_dates = [d.iloc[-1] + pd.Timedelta(weeks=i + 1) for i in range(HORIZON)]
    ax.axvspan(d.iloc[te.start], d.iloc[-1], color=RUST, alpha=0.06)
    ax.axvspan(d.iloc[-1], fc_dates[-1], color=AMBER, alpha=0.07)
    ax.plot(d, r["y"], color=INK, lw=1.6, label="Actual history")
    ax.plot(d.iloc[te], r["pred_bt"], color=RUST, lw=2.2,
            label=f"Model on held-out weeks ({r['m_mape']:.1f}% MAPE)")
    ax.fill_between(fc_dates, r["lo"], r["hi"], color=AMBER, alpha=0.18)
    ax.plot(fc_dates, r["fmean"], color=AMBER, lw=2.2, ls="--", label="Forecast + 95% interval")
    ax.set_title("Summit Mechanical: two-quarter revenue forecast, validated on a 26-week backtest",
                 fontsize=12, color=INK, loc="left", weight="bold")
    ax.set_ylabel("Weekly revenue ($)", color=STONE, fontsize=9)
    ax.yaxis.set_major_formatter(lambda x, _: f"${x/1e6:.1f}M")
    ax.tick_params(colors=STONE, labelsize=8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E1DED7", lw=0.8)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.margins(x=0.01)
    fig.text(0.011, 0.008, "Fictional demonstration data. Grey Matter Analytics",
             fontsize=7, color=STONE, style="italic")
    fig.tight_layout(); fig.savefig("outputs/forecast.png", bbox_inches="tight")
    print("Wrote outputs/forecast.png")


if __name__ == "__main__":
    main()
