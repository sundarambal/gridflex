"""Make SIMULATED hourly load data for the three microgrids.

Run:  python make_load_data.py
Out:  load_data.csv  (2025-01-01 to yesterday, plus 3 days with empty load)

All numbers here are ASSUMPTIONS, not measurements.
"""
import numpy as np
import pandas as pd

PEAK_KW = 50.0          # assumed: "50 kW" in the sketch = peak load of each microgrid
START = "2025-01-01"
SEED = 42


def shape(points):
    """Turn a few (hour, level) points into 24 hourly values."""
    hours, levels = zip(*points)
    return np.interp(np.arange(24), hours, levels, period=24)


# Daily shapes (0 = nothing, 1 = that consumer's full load)
COLLEGE = shape([(0, .08), (6, .10), (9, .85), (12, 1.0), (13, .80), (15, .95), (17, .50), (20, .12)])
HOMES = shape([(0, .30), (4, .25), (7, .75), (10, .35), (15, .30), (18, .65), (20, 1.0), (22, .75)])
INDUSTRY = shape([(0, .30), (6, .35), (9, .90), (11, 1.0), (13, .80), (15, .98), (18, .60), (21, .35)])
HOSPITAL = shape([(0, .55), (5, .55), (9, .90), (12, 1.0), (16, .90), (20, .75), (23, .60)])
EV = shape([(0, .35), (3, .15), (8, .10), (12, .20), (17, .35), (19, .90), (21, 1.0), (23, .65)])


def holidays():
    days = []
    for year in (2025, 2026, 2027):
        for md in ("01-01", "01-14", "01-15", "01-16", "01-26", "04-14",
                   "05-01", "08-15", "10-02", "12-25"):
            days.append(f"{year}-{md}")
    days += ["2025-10-20", "2026-11-08", "2027-10-29"]   # Deepavali
    return set(pd.to_datetime(days))


def main():
    today = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize()
    end = today + pd.Timedelta(days=3)        # forecast today and the next 2 days

    # Always generate the same long period, so past values never change between runs
    t = pd.date_range(START, "2027-12-31 23:00", freq="h")
    n, ndays = len(t), len(t) // 24
    rng = np.random.default_rng(SEED)
    hour = t.hour.values
    day = t.normalize()
    doy = t.dayofyear.values

    sunday = (t.dayofweek == 6)
    saturday = (t.dayofweek == 5)
    holiday = day.isin(holidays())
    vacation = ((t.month == 5) | ((t.month == 6) & (t.day <= 15)))   # college summer break
    off = sunday | holiday

    # Simulated temperature (hot in April-May, hottest at about 3 pm)
    season = 26.5 + 3.0 * np.cos(2 * np.pi * (doy - 115) / 365)
    daily = 4.5 * np.cos(2 * np.pi * (hour - 15) / 24)
    weather = np.zeros(ndays)
    for i in range(1, ndays):
        weather[i] = 0.7 * weather[i - 1] + rng.normal(0, 0.9)
    temp = season + daily + np.repeat(weather, 24)
    temp_fc = temp + np.repeat(rng.normal(0, 0.8, ndays), 24)   # imperfect temperature forecast
    hot = np.clip(temp - 27, 0, None)                           # fans and AC

    def noise(day_sd, hour_sd):
        """Random variation: some for the whole day, some for each hour."""
        d = np.repeat(rng.normal(0, day_sd, ndays), 24)
        h = rng.normal(0, hour_sd, n)
        return np.clip(1 + d + h, 0.5, 1.6)

    college_f = np.where(off, 0.15, np.where(vacation, 0.30, np.where(saturday, 0.60, 1.0)))
    college = COLLEGE[hour] * college_f * (1 + 0.035 * hot) * noise(0.07, 0.06)
    home_f = np.where(off, 1.12, 1.0)
    homes = HOMES[hour] * home_f * (1 + 0.030 * hot) * noise(0.05, 0.10)
    phantom = 0.06                                              # standby "phantom load" in homes
    ind_f = np.where(off, 0.30, np.where(saturday, 0.75, 1.0))
    industry = INDUSTRY[hour] * ind_f * (1 + 0.020 * hot) * noise(0.06, 0.06)
    hospital = HOSPITAL[hour] * (1 + 0.030 * hot) * noise(0.03, 0.05)
    homes3 = HOMES[hour] * home_f * (1 + 0.030 * hot) * noise(0.05, 0.10)
    ev = EV[hour] * noise(0.20, 0.25)

    raw = {
        "mg1_kw": 0.35 * college + 0.65 * (homes + phantom),     # school/college + homes
        "mg2_kw": industry,                                      # industry / IT park
        "mg3_kw": 0.28 * hospital + 0.30 * (homes3 + phantom) + 0.42 * ev,
    }

    df = pd.DataFrame({"time": t, "temp_c": temp_fc.round(1),
                       "holiday": off.astype(int), "vacation": vacation.astype(int)})
    ref = (t >= "2025-01-01") & (t < "2026-01-01")               # 2025 sets the 50 kW scale
    for name, x in raw.items():
        df[name] = (x * PEAK_KW / np.quantile(x[ref], 0.999)).clip(0, PEAK_KW).round(2)
    df["total_kw"] = df[["mg1_kw", "mg2_kw", "mg3_kw"]].sum(axis=1).round(2)

    df = df[df.time < end].copy()
    df.loc[df.time >= today, ["mg1_kw", "mg2_kw", "mg3_kw", "total_kw"]] = np.nan
    df.to_csv("load_data.csv", index=False, date_format="%Y-%m-%d %H:%M")

    hist = df.dropna()
    peaks = hist[["mg1_kw", "mg2_kw", "mg3_kw"]].max()
    print("Saved load_data.csv (SIMULATED data)")
    print("Peak of each microgrid, kW:", peaks.round(1).to_dict())
    print("Peak of whole system, kW:  ", round(hist.total_kw.max(), 1))
    print("Diversity factor:          ", round(peaks.sum() / hist.total_kw.max(), 2))


if __name__ == "__main__":
    main()
