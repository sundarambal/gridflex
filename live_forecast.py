"""Forecast tomorrow's sunlight and wind (Indian time).

Run in the same folder, with the SAME coordinates you trained with:
  python live_forecast.py --lat <LAT> --lon <LON>
Needs dataset.csv, forecast_ghi.csv and forecast_wind.csv from forecast_day_ahead.py
"""
import argparse
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor
from forecast_day_ahead import FC_VARS, QUANTILES, features, clear_sky

SHIFT = -1  # from your "Time-alignment check ... using -1" line
CACHE = "last_download.csv"


def download(lat, lon):
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={"latitude": lat, "longitude": lon, "hourly": ",".join(FC_VARS),
                "models": "ecmwf_ifs025", "wind_speed_unit": "ms",
                "timezone": "GMT", "forecast_days": 4},
        timeout=60)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    df.index = pd.to_datetime(df.pop("time"), utc=True)
    df = df.astype(float)
    df.to_csv(CACHE)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    a = ap.parse_args()

    train = pd.read_csv("dataset.csv", index_col=0, parse_dates=True)
    tomorrow = (pd.Timestamp.now("Asia/Kolkata") + pd.Timedelta(days=1)).date()
    hours = pd.date_range(pd.Timestamp(tomorrow, tz="Asia/Kolkata") - pd.Timedelta(minutes=30),
                          periods=24, freq="h").tz_convert("UTC")  # whole UTC hours

    try:
        fc, source = download(a.lat, a.lon), "new download"
    except requests.RequestException as e:
        print("Download failed:", e)
        try:
            fc, source = pd.read_csv(CACHE, index_col=0, parse_dates=True), "saved earlier download"
        except FileNotFoundError:
            fc, source = None, None
    if fc is not None:
        fc = fc.shift(SHIFT).reindex(hours)
        if fc[FC_VARS].isna().any().any():
            fc = None

    out = pd.DataFrame(index=hours)
    for name in ["ghi", "wind"]:
        known = train.dropna(subset=[name] + FC_VARS)
        if fc is None:  # fallback: the usual value for this month and hour
            usual = known[name].groupby([known.index.month, known.index.hour])
            keys = pd.MultiIndex.from_arrays([hours.month, hours.hour])
            pred = np.column_stack([usual.quantile(q).reindex(keys).values for q in QUANTILES])
            source = "FALLBACK: past averages, not a real forecast"
        else:
            x, x_new = features(known, a.lat, a.lon), features(fc, a.lat, a.lon)
            pred = np.column_stack([
                HistGradientBoostingRegressor(
                    loss="quantile", quantile=q, learning_rate=0.05, max_iter=300,
                    min_samples_leaf=50, random_state=0).fit(x, known[name]).predict(x_new)
                for q in QUANTILES])
        pred = np.clip(np.sort(pred, axis=1), 0, None)
        if fc is not None:  # same range correction as calibrate.py, from past test errors
            past = pd.read_csv(f"forecast_{name}.csv", index_col=0, parse_dates=True)
            if name == "ghi":
                past = past[past.ecmwf_raw > 20]
            add = np.maximum(past.p10 - past.obs, past.obs - past.p90).dropna().quantile(0.8)
            active = fc.shortwave_radiation.values > 20 if name == "ghi" else np.ones(24, bool)
            pred[:, 0] = np.where(active, np.minimum(np.clip(pred[:, 0] - add, 0, None), pred[:, 1]), pred[:, 0])
            pred[:, 2] = np.where(active, np.maximum(pred[:, 2] + add, pred[:, 1]), pred[:, 2])
        if name == "ghi":  # no sunlight at night
            pred[clear_sky(hours, a.lat, a.lon).values <= 0] = 0
        for i, q in enumerate(["p10", "p50", "p90"]):
            out[f"{name}_{q}"] = pred[:, i]

    out.index = out.index.tz_convert("Asia/Kolkata").strftime("%Y-%m-%d %H:%M")
    out.index.name = "time_IST"
    out = out.round(1)
    out.to_csv("live_forecast.csv")
    print(f"Forecast for {tomorrow}  ({source})")
    print("ghi = sunlight in W/m2, wind = m/s")
    print(out.to_string())


if __name__ == "__main__":
    main()