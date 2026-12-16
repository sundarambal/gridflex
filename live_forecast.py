"""Forecast the next 24 hours of sunlight and wind in 15-minute steps (Indian time).

Run in the folder that has dataset.csv, forecast_ghi.csv and forecast_wind.csv
(made by forecast_day_ahead.py), with the SAME coordinates you trained with:
  python live_forecast.py --lat <LAT> --lon <LON>

Writes live_forecast.csv (15 min), live_forecast_30min.csv and live_meta.json.
If it can only produce the past-averages fallback it stops with an error, so a
fake forecast is never published. Use --allow-fallback to override.

Notes
- Wind is the NASA reference height (50 m above ground), not 10 m or hub height.
- The model was trained on forecasts made 24 h ahead. Using it on newer forecasts
  (shorter lead) is an approximation.
- 15-minute values are interpolated from hourly forecasts. Cloud ramps inside an
  hour are NOT forecast by this.
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor

from forecast_day_ahead import FC_VARS, QUANTILES, clear_sky, features

SHIFT = -1          # from the "Time-alignment check ... using -1" line
CACHE = "last_download.csv"
IST = "Asia/Kolkata"
STEPS = 96          # 24 h of 15-minute steps
BLOCK_H = 3         # the range is widened separately for each 3-hour block of the day
H = pd.Timedelta(hours=1)


# ---------- download ----------
def download(lat, lon, tries=4):
    error = None
    for k in range(tries):
        try:
            r = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={"latitude": lat, "longitude": lon, "hourly": ",".join(FC_VARS),
                        "models": "ecmwf_ifs025", "wind_speed_unit": "ms",
                        "timezone": "GMT", "past_days": 1, "forecast_days": 3},
                headers={"User-Agent": "gridflex-student-project"}, timeout=60)
            r.raise_for_status()
            df = pd.DataFrame(r.json()["hourly"])
            df.index = pd.to_datetime(df.pop("time"), utc=True)
            df = df.astype(float)
            df.to_csv(CACHE)
            return df
        except (requests.RequestException, KeyError, ValueError) as e:
            error = e
            print(f"Download attempt {k + 1} failed: {e}")
            if k < tries - 1:
                time.sleep(10 * (k + 1))
    raise error


# ---------- hourly model ----------
def widening(name):
    """How far to widen P10-P90, per 3-hour block of the day, from past test errors."""
    past = pd.read_csv(f"forecast_{name}.csv", index_col=0, parse_dates=True).dropna(subset=["obs"])
    if name == "ghi":
        past = past[past.ecmwf_raw > 20]
    idx = past.index if past.index.tz is not None else past.index.tz_localize("UTC")
    block = np.asarray((idx.tz_convert(IST) + pd.Timedelta(minutes=30)).hour // BLOCK_H)
    miss = np.maximum(past.p10 - past.obs, past.obs - past.p90)   # negative = inside the range
    add = miss.groupby(block).quantile(0.8)
    few = miss.groupby(block).size() < 100
    add[few] = miss.quantile(0.8)
    return add


def model_hourly(train, fc, labels, lat, lon):
    out = {}
    block = np.asarray((labels.tz_convert(IST) + pd.Timedelta(minutes=30)).hour // BLOCK_H)
    for name in ["ghi", "wind"]:
        known = train.dropna(subset=[name] + FC_VARS)
        x, x_new = features(known, lat, lon), features(fc, lat, lon)
        pred = np.column_stack([
            HistGradientBoostingRegressor(
                loss="quantile", quantile=q, learning_rate=0.05, max_iter=300,
                min_samples_leaf=50, random_state=0).fit(x, known[name]).predict(x_new)
            for q in QUANTILES])
        pred = np.clip(np.sort(pred, axis=1), 0, None)
        add = widening(name)
        a = pd.Series(block).map(add).fillna(add.mean()).values
        on = fc["shortwave_radiation"].values > 20 if name == "ghi" else np.ones(len(fc), bool)
        pred[:, 0] = np.where(on, np.minimum(np.clip(pred[:, 0] - a, 0, None), pred[:, 1]), pred[:, 0])
        pred[:, 2] = np.where(on, np.maximum(pred[:, 2] + a, pred[:, 1]), pred[:, 2])
        out[name] = pred
    return out


def climatology(train, labels):
    out = {}
    for name in ["ghi", "wind"]:
        known = train[name].dropna()
        g = known.groupby([known.index.month, known.index.hour])
        keys = pd.MultiIndex.from_arrays([labels.month, labels.hour])
        out[name] = np.column_stack(
            [g.quantile(q).reindex(keys).fillna(known.quantile(q)).values for q in QUANTILES])
    return out


# ---------- hourly -> 15 minutes ----------
def cs_at(times, lat, lon):
    """Clear-sky sunlight at exact instants (clear_sky() evaluates 30 min after its index)."""
    t = pd.DatetimeIndex(times).tz_convert("UTC") - pd.Timedelta(minutes=30)
    return clear_sky(t, lat, lon).values


def quarter_hours(hourly, centres, slots, lat, lon):
    """Hourly values sit at the middle of their hour (Indian time, on the hour).
    Wind: straight-line interpolation. Sunlight: interpolate the cloud factor
    (sunlight / clear-sky) and multiply by the clear-sky curve of each 15-min step,
    so sunrise and sunset ramp up and down smoothly."""
    pos = lambda idx: np.asarray((idx - centres[0]) / H, dtype=float)
    xc, xs = pos(centres), pos(slots + pd.Timedelta(minutes=7.5))
    wind = np.column_stack([np.interp(xs, xc, hourly["wind"][:, i]) for i in range(3)])
    sub = np.column_stack([cs_at(centres + pd.Timedelta(minutes=m), lat, lon)
                           for m in (-22.5, -7.5, 7.5, 22.5)])
    cs_hour = sub.mean(axis=1)
    ok = cs_hour > 20
    cs_slot = cs_at(slots + pd.Timedelta(minutes=7.5), lat, lon)
    ghi = np.zeros((len(slots), 3))
    if ok.any():
        kt = np.clip(hourly["ghi"][ok] / cs_hour[ok][:, None], 0, 1.3)
        for i in range(3):
            ghi[:, i] = np.interp(xs, xc[ok], kt[:, i]) * cs_slot
    return ghi, wind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--allow-fallback", action="store_true")
    a = ap.parse_args()

    train = pd.read_csv("dataset.csv", index_col=0, parse_dates=True)
    now = pd.Timestamp.now(IST)
    start = now.ceil("15min")
    slots = pd.date_range(start, periods=STEPS, freq="15min")        # start of each step
    centres = pd.date_range(start.floor("h") - 2 * H, periods=STEPS // 4 + 5, freq="h")
    labels = (centres - pd.Timedelta(minutes=30)).tz_convert("UTC")  # training-style hour labels

    fc, source, problem = None, None, None
    try:
        fc, source = download(a.lat, a.lon), "ECMWF IFS forecast (new download)"
    except Exception as e:
        problem = str(e)[:200]
        print("Download failed:", e)
        try:
            fc, source = pd.read_csv(CACHE, index_col=0, parse_dates=True), "ECMWF IFS forecast (saved earlier download)"
        except FileNotFoundError:
            pass
    if fc is not None:
        fc = fc.shift(SHIFT).reindex(labels)
        if fc[FC_VARS].isna().any().any():
            print("The forecast does not cover the whole 24 hours.")
            fc = None

    if fc is not None:
        hourly = model_hourly(train, fc, labels, a.lat, a.lon)
    elif a.allow_fallback:
        hourly, source = climatology(train, labels), "FALLBACK: past averages, not a real forecast"
    else:
        print("STOPPED: no usable forecast, and the past-averages fallback is not published.", file=sys.stderr)
        sys.exit(1)

    ghi, wind = quarter_hours(hourly, centres, slots, a.lat, a.lon)
    out = pd.DataFrame(np.hstack([ghi, wind]).round(1), index=slots.tz_localize(None),
                       columns=[f"{n}_{q}" for n in ("ghi", "wind") for q in ("p10", "p50", "p90")])
    out.index.name = "time_IST"
    out.to_csv("live_forecast.csv", date_format="%Y-%m-%d %H:%M")

    r = out.resample("30min")
    half = r.mean()[r.count()["ghi_p50"] == 2].round(1)    # for merging with 30-minute load data
    half.to_csv("live_forecast_30min.csv", date_format="%Y-%m-%d %H:%M")

    meta = {"issued_at_IST": now.strftime("%Y-%m-%d %H:%M"),
            "first_step": slots[0].strftime("%Y-%m-%d %H:%M"),
            "last_step": slots[-1].strftime("%Y-%m-%d %H:%M"),
            "step_minutes": 15, "steps": STEPS, "source": source, "download_problem": problem,
            "wind_height_m": 50, "model_trained_through": str(train.index.max().date())}
    json.dump(meta, open("live_meta.json", "w"), indent=1)

    print(f"Issued {meta['issued_at_IST']} IST | {meta['first_step']} to {meta['last_step']} | {source}")
    print("ghi = sunlight W/m2, wind = m/s at 50 m. Every hour shown; the file has every 15 min.")
    print(out.iloc[::4].to_string())


if __name__ == "__main__":
    main()
