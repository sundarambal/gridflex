"""Day-ahead (24 h lead) solar and wind forecast: ECMWF forecast + learned site correction.

Run:  python forecast_day_ahead.py --lat <LAT> --lon <LON>
Needs: numpy, pandas, scikit-learn, requests

Your own sensor data (optional): --obs my_sensors.csv
  columns: time (UTC, start of hour), ghi (W/m2, hourly mean), wind (m/s)
"""
import argparse
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor

START = "2024-03-01"
FC_VARS = ["shortwave_radiation", "cloud_cover", "temperature_2m", "wind_speed_100m"]
QUANTILES = (0.1, 0.5, 0.9)


# ---------- data ----------
def fetch_forecasts(lat, lon, start, end):
    """ECMWF IFS values as predicted 24 h before each valid hour (Open-Meteo archive)."""
    r = requests.get(
        "https://previous-runs-api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
            "hourly": ",".join(f"{v}_previous_day1" for v in FC_VARS),
            "models": "ecmwf_ifs025", "wind_speed_unit": "ms", "timezone": "GMT",
        },
        timeout=120,
    )
    r.raise_for_status()
    h = r.json()["hourly"]
    df = pd.DataFrame(h)
    df.index = pd.to_datetime(df.pop("time"), utc=True)
    df.columns = [c.replace("_previous_day1", "") for c in df.columns]
    return df.astype(float)


def fetch_nasa_power(lat, lon, start, end):
    """Satellite/reanalysis estimates, used as a stand-in until you have sensors."""
    r = requests.get(
        "https://power.larc.nasa.gov/api/temporal/hourly/point",
        params={
            "parameters": "ALLSKY_SFC_SW_DWN,WS50M", "community": "RE",
            "latitude": lat, "longitude": lon, "format": "JSON", "time-standard": "UTC",
            "start": start.replace("-", ""), "end": end.replace("-", ""),
        },
        timeout=300,
    )
    r.raise_for_status()
    p = r.json()["properties"]["parameter"]
    df = pd.DataFrame({"ghi": p["ALLSKY_SFC_SW_DWN"], "wind": p["WS50M"]})
    df.index = pd.to_datetime(df.index, format="%Y%m%d%H", utc=True)
    return df.astype(float).replace(-999.0, np.nan)  # -999 = missing


def align(obs, fc):
    """The two sources may label an hour by its start or its end. Pick the best shift."""
    scores = {s: obs["ghi"].corr(fc["shortwave_radiation"].shift(s).reindex(obs.index))
              for s in (-1, 0, 1)}
    best = max(scores, key=scores.get)
    print("Time-alignment check (correlation by hour shift):",
          {k: round(v, 3) for k, v in scores.items()}, "-> using", best)
    return obs.join(fc.shift(best), how="inner")


# ---------- features ----------
def clear_sky(index, lat, lon):
    """Haurwitz clear-sky irradiance at the middle of each hour (W/m2)."""
    t = index + pd.Timedelta(minutes=30)
    doy = t.dayofyear.values
    hour = t.hour.values + t.minute.values / 60
    decl = np.radians(23.45) * np.sin(2 * np.pi * (284 + doy) / 365)
    b = 2 * np.pi * (doy - 81) / 364
    eot = 9.87 * np.sin(2 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)  # minutes
    angle = np.radians(15 * (hour + lon / 15 + eot / 60 - 12))
    phi = np.radians(lat)
    cz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(angle)
    cz = np.clip(cz, 0, None)
    return pd.Series(1098 * cz * np.exp(-0.059 / np.maximum(cz, 1e-3)), index=index)


def features(df, lat, lon):
    """Only things known 24 h ahead: the forecast, the sun position, the calendar."""
    x = df[FC_VARS].copy()
    x["clear_sky"] = clear_sky(df.index, lat, lon)
    x["hour"] = df.index.hour
    x["doy"] = df.index.dayofyear
    return x


# ---------- training and verification ----------
def walk_forward(x, y, test_months):
    """For each test month, train only on data that ended at least 24 h before it."""
    month = x.index.tz_localize(None).to_period("M")
    parts = []
    for m in month.unique()[-test_months:]:
        test = month == m
        train = x.index < x.index[test][0] - pd.Timedelta(hours=24)
        if train.sum() < 24 * 90:
            continue
        pred = {}
        for q in QUANTILES:
            model = HistGradientBoostingRegressor(
                loss="quantile", quantile=q, learning_rate=0.05,
                max_iter=300, min_samples_leaf=50, random_state=0)
            model.fit(x[train], y[train])
            pred[q] = model.predict(x[test])
        # sort so that P10 <= P50 <= P90, and no negative power
        s = np.clip(np.sort(np.column_stack([pred[q] for q in QUANTILES]), axis=1), 0, None)
        out = pd.DataFrame(s, index=x.index[test], columns=["p10", "p50", "p90"])
        past = y[train]
        clim = past.groupby([past.index.month, past.index.hour]).mean()
        keys = pd.MultiIndex.from_arrays([out.index.month, out.index.hour])
        out["climatology"] = clim.reindex(keys).fillna(past.mean()).values
        parts.append(out)
    if not parts:
        raise SystemExit("Not enough history: need over 90 days before the first test month.")
    return pd.concat(parts)


def report(name, d, mask):
    d = d[mask].dropna()
    if len(d) < 50:
        print(f"  {name}: too few hours ({len(d)})")
        return
    mae = {c: (d[c] - d.obs).abs().mean() for c in ["persistence", "climatology", "ecmwf_raw", "p50"]}
    best = min((k for k in mae if k != "p50"), key=mae.get)
    err = d.p50 - d.obs
    cover = ((d.obs >= d.p10) & (d.obs <= d.p90)).mean()
    print(f"  {name} ({len(d)} h)")
    print("    MAE  " + "  ".join(f"{k}={v:.2f}" for k, v in mae.items()))
    print(f"    model RMSE={np.sqrt((err**2).mean()):.2f} bias={err.mean():+.2f}  "
          f"skill vs {best}={1 - mae['p50'] / mae[best]:+.1%}  P10-P90 coverage={cover:.0%}")


def run(data, lat, lon, test_months=12):
    x = features(data, lat, lon)
    results = {}
    for target, raw in [("ghi", "shortwave_radiation"), ("wind", "wind_speed_100m")]:
        ok = data[target].notna() & data[FC_VARS].notna().all(axis=1)
        y = data.loc[ok, target]
        out = walk_forward(x[ok], y, test_months)
        full = data[target]
        day_before = out.index - pd.Timedelta(hours=24)
        persist = full.reindex(day_before).values
        if target == "ghi":  # smart persistence: yesterday's cloud factor x today's clear sky
            cs = x["clear_sky"]
            factor = (full / cs.where(cs > 20)).clip(0, 1.2)
            persist = factor.reindex(day_before).fillna(0).values * cs.reindex(out.index).values
        out["obs"] = y.reindex(out.index)
        out["persistence"] = persist
        out["ecmwf_raw"] = data[raw].reindex(out.index)

        print(f"\n=== {target} ===")
        monsoon = out.index.month.isin([6, 7, 8, 9])
        if target == "ghi":
            cs = x["clear_sky"].reindex(out.index)
            day = cs > 20
            report("daylight", out, day)
            report("cloudy daylight", out, day & (out.obs < 0.5 * cs))
            report("monsoon daylight", out, day & monsoon)
        else:
            report("all hours", out, out.obs.notna())
            report("calm (<3 m/s)", out, out.obs < 3)
            report("monsoon", out, monsoon)
        out.to_csv(f"forecast_{target}.csv")
        results[target] = out
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--obs", help="CSV of your own measurements")
    ap.add_argument("--end", default=str((pd.Timestamp.now("UTC") - pd.Timedelta(days=10)).date()))
    a = ap.parse_args()

    if a.obs:
        obs = pd.read_csv(a.obs)
        obs.index = pd.to_datetime(obs.pop("time"), utc=True)
    else:
        obs = fetch_nasa_power(a.lat, a.lon, START, a.end)
    fc = fetch_forecasts(a.lat, a.lon, START, a.end)
    data = align(obs, fc)
    data.to_csv("dataset.csv")
    run(data, a.lat, a.lon)


if __name__ == "__main__":
    main()