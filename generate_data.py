"""
Generate a synthetic but realistic weekly history for a fictional 3-branch
mechanical contractor, "Summit Mechanical Services" (HVAC + plumbing,
residential + commercial).

FICTIONAL and clearly labelled. The generating process is documented so the
forecast can be judged on a known signal: the two-peak seasonality every
mechanical shop lives with (a summer cooling surge and a winter heating surge),
a modest growth trend, weather events (heat waves / cold snaps) that land on
different weeks each year, and multiplicative noise.

Run:  python generate_data.py
Out:  data/weekly_company.csv   (company weekly revenue + weather feature)
      data/branch_division.csv  (revenue + gross profit by branch x division)
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(7)
N_WEEKS = 157
WEEKS_PER_YEAR = 52.1775

BRANCHES = ["West", "Central", "East"]
BRANCH_SHARE = {"West": 0.45, "Central": 0.35, "East": 0.20}
TECHS = {"West": 30, "Central": 22, "East": 11}          # 63 field techs total
DIVISIONS = ["HVAC", "Plumbing"]
DIV_SHARE = {"HVAC": 0.62, "Plumbing": 0.38}

# gross margin by (branch, division) -> East runs the best margins; plumbing
# out-earns HVAC per dollar across the board.
MARGIN = {
    ("West", "HVAC"): 0.315, ("West", "Plumbing"): 0.360,
    ("Central", "HVAC"): 0.322, ("Central", "Plumbing"): 0.368,
    ("East", "HVAC"): 0.352, ("East", "Plumbing"): 0.398,
}

def two_peak_seasonal(week_idx):
    """Summer cooling peak + winter heating peak (dominant semiannual term)."""
    t = 2 * np.pi * week_idx / WEEKS_PER_YEAR
    return (1.00
            + 0.060 * np.sin(t + 1.1)     # mild annual asymmetry
            + 0.078 * np.cos(2 * t + 0.5) # the two seasonal peaks
            + 0.020 * np.sin(3 * t))

def weather_feature(week_idx):
    """Known weather-event intensity; events fall on different weeks each year."""
    period = round(WEEKS_PER_YEAR)
    intensity = np.zeros(len(week_idx), dtype=float)
    # per-year event weeks (week-of-year) and magnitudes, drawn once, seeded
    events_by_year = {
        0: [(28, 0.30), (2, 0.20)],
        1: [(31, 0.38), (49, 0.24), (24, 0.18)],
        2: [(26, 0.26), (51, 0.34), (6, 0.16)],
        3: [(30, 0.28), (1, 0.20)],
    }
    for i, w in enumerate(week_idx):
        yr = int(w) // period
        woy = int(w) % period
        for ew, mag in events_by_year.get(yr, []):
            if woy == ew:
                intensity[i] += mag
    return intensity

def main():
    week = np.arange(N_WEEKS)
    base = 775_000.0
    ANNUAL_GROWTH = 1.185                          # ~18.5%/yr, compounding
    trend = base * (ANNUAL_GROWTH ** (week / WEEKS_PER_YEAR))
    seasonal = two_peak_seasonal(week)
    weather = weather_feature(week)
    noise = RNG.lognormal(mean=0.0, sigma=0.063, size=N_WEEKS)
    revenue = trend * seasonal * (1 + weather) * noise

    start = pd.Timestamp("2023-07-03")           # start in summer peak season
    dates = [start + pd.Timedelta(weeks=int(w)) for w in week]
    comp = pd.DataFrame({
        "week_start": dates, "week_index": week,
        "revenue": revenue.round(2), "weather_intensity": weather.round(3),
    })
    comp.to_csv("data/weekly_company.csv", index=False)

    # allocate to branch x division with small idiosyncratic noise
    rows = []
    for i, w in enumerate(week):
        for b in BRANCHES:
            bshare = BRANCH_SHARE[b] * (1 + RNG.normal(0, 0.02))
            for dv in DIVISIONS:
                rev = revenue[i] * bshare * DIV_SHARE[dv] * (1 + RNG.normal(0, 0.03))
                gp = rev * MARGIN[(b, dv)]
                rows.append((dates[i], int(w), b, dv, round(rev, 2), round(gp, 2)))
    bd = pd.DataFrame(rows, columns=["week_start", "week_index", "branch",
                                     "division", "revenue", "gross_profit"])
    bd.to_csv("data/branch_division.csv", index=False)

    print(f"Wrote data/weekly_company.csv ({len(comp)} weeks) and data/branch_division.csv")
    print(f"Mean company weekly revenue: ${comp.revenue.mean():,.0f}")

if __name__ == "__main__":
    main()
