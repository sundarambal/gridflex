"""Validate the GridFlex LSTM on real feeder data (SALTLoad).

Run:  python validate_lstm.py            full test (slow, 20 to 60 minutes on a CPU)
      python validate_lstm.py --quick    3 epochs, only to check that the script runs
In:   saltload_hourly.csv   (made by prepare_saltload.py)
Out:  validation_results.json   (read by build_site.py)

How the test works
  * The model is trained only on days BEFORE the test period, then predicts the test days.
  * It is re-trained every RETRAIN_MONTHS months (walk-forward), never using future data.
  * The model's inputs stop at the end of day D-3, so each forecast is 2 to 3 days ahead.
    The baselines below use only information available at that same time.
  * Hours that were filled in by prepare_saltload.py are NOT scored.
"""
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd

import forecast_load_lstm as fl

SERIES = {"feeder_kw": "FEEDER"}     # one real feeder; your simulated MG1 to MG3 are not used here
TEST_START = "2025-01-01"     # everything before this date is training data
RETRAIN_MONTHS = 3
GAP_DAYS = 3                  # training stops this many days before each test block
MAX_FILLED_TRAIN = 0.25       # skip training days with more than 25% filled-in hours
MIN_VALID_HOURS = 20          # a test day needs this many real hours to be scored


def load_data():
    df = pd.read_csv("saltload_hourly.csv", parse_dates=["time"]).sort_values("time")
    first = df.time.iloc[0]
    if first != first.normalize():
        df = df[df.time >= first.normalize() + pd.Timedelta(days=1)]
    df = df.iloc[: len(df) // 24 * 24].reset_index(drop=True)
    if not (df.time.diff().dropna() == pd.Timedelta(hours=1)).all():
        raise SystemExit("saltload_hourly.csv must have one row per hour with no gaps. "
                         "Run prepare_saltload.py again.")
    if "filled" not in df:
        df["filled"] = 0
    return df


def validate_one(df, col, label):
    n = len(df) // 24
    scale = float(np.quantile(df.loc[df.time < TEST_START, col], 0.999))
    enc, ahead, y, base, first = fl.build(df, col, scale)

    dates = pd.to_datetime(df.time.values.reshape(n, 24)[first:, 0])
    filled = df.filled.values.reshape(n, 24)[first:] > 0
    holiday = df.holiday.values.reshape(n, 24)[first:, 0] > 0
    filled_share = filled.mean(axis=1)

    test_start = pd.Timestamp(TEST_START)
    starts = [test_start] + [s for s in pd.date_range(test_start, dates[-1], freq=f"{RETRAIN_MONTHS}MS")
                             if s > test_start]
    ends = starts[1:] + [dates[-1] + pd.Timedelta(days=1)]

    idx_all, out_all = [], []
    for s, e in zip(starts, ends):
        test = (dates >= s) & (dates < e)
        if not test.any():
            continue
        train = (dates < s - pd.Timedelta(days=GAP_DAYS)) & (filled_share <= MAX_FILLED_TRAIN)
        print(f"  {label}: train on {int(train.sum())} days, test {s.date()} to {(e - pd.Timedelta(days=1)).date()}",
              flush=True)
        out_all.append(fl.train_predict(enc, ahead, y, train, test))
        idx_all.append(np.where(test)[0])
    idx = np.concatenate(idx_all)
    out = np.concatenate(out_all)                                  # (days, 24, 3) in scaled units

    p = np.clip((base[idx][:, :, None] + out) * scale, 0, None)    # P10, P50, P90 in kW
    act = (y.numpy()[idx] + base[idx]) * scale
    ok = ~filled[idx]

    s = pd.Series(df[col].values)
    week = s.shift(168).values.reshape(n, 24)[first:][idx]         # same hour, last week
    three = s.shift(72).values.reshape(n, 24)[first:][idx]         # same hour, 3 days earlier
    avg4 = base[idx] * scale                                       # 4-week average for the hour

    def mae(pred):
        return float(np.abs(pred - act)[ok].mean())

    p10, p50, p90 = p[:, :, 0], p[:, :, 1], p[:, :, 2]
    mean_load = float(act[ok].mean())
    model_mae = mae(p50)
    baselines = {"Same hour last week": mae(week), "4-week average": mae(avg4),
                 "Same hour 3 days earlier": mae(three)}
    best = min(baselines.values())

    err = np.abs(p50 - act)
    day_ok = ok.sum(axis=1) >= MIN_VALID_HOURS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        daily_mae = np.nanmean(np.where(ok, err, np.nan), axis=1)
    daily_pct = daily_mae / mean_load * 100

    peak_err, peak_time_err = [], []
    for d in np.where(day_ok)[0]:
        h = int(np.argmax(np.where(ok[d], act[d], -np.inf)))
        peak_err.append(abs(p50[d, h] - act[d, h]))
        peak_time_err.append(abs(int(np.argmax(p50[d])) - h))

    by_hour = [round(float(err[:, h][ok[:, h]].mean() / mean_load * 100), 2) for h in range(24)]

    valid_days = np.where(day_ok)[0]
    worst = int(valid_days[np.argmax(daily_pct[valid_days])])
    typical = int(valid_days[np.argmin(np.abs(daily_pct[valid_days] - np.median(daily_pct[valid_days])))])

    def day(d):
        return {"date": str(dates[idx[d]].date()), "mae_pct": round(float(daily_pct[d]), 1),
                "holiday": bool(holiday[idx[d]]), "filled_hours": int(filled[idx[d]].sum()),
                "hours": [f"{h:02d}:00" for h in range(24)],
                "p10": np.round(p10[d], 2).tolist(), "p50": np.round(p50[d], 2).tolist(),
                "p90": np.round(p90[d], 2).tolist(), "actual": np.round(act[d], 2).tolist()}

    return {
        "mean_load_kw": round(mean_load, 2),
        "mae_kw": round(model_mae, 3),
        "mae_pct": round(model_mae / mean_load * 100, 2),
        "rmse_kw": round(float(np.sqrt(((p50 - act)[ok] ** 2).mean())), 3),
        "baselines_mae_pct": {k: round(v / mean_load * 100, 2) for k, v in baselines.items()},
        "vs_best_baseline_pct": round((best - model_mae) / best * 100, 1),
        "coverage_pct": round(float(((act >= p10) & (act <= p90))[ok].mean() * 100), 1),
        "peak_hour_err_kw": round(float(np.mean(peak_err)), 2),
        "peak_time_err_h": round(float(np.mean(peak_time_err)), 2),
        "by_hour_mae_pct": by_hour,
        "worst_day": day(worst),
        "typical_day": day(typical),
        "test_days": int(day_ok.sum()),
        "test_hours_scored_pct": round(float(ok.mean() * 100), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 epochs, only to test the script")
    a = ap.parse_args()
    if a.quick:
        fl.EPOCHS = 3

    df = load_data()
    meta_in = {}
    if os.path.exists("saltload_meta.json"):
        with open("saltload_meta.json") as f:
            meta_in = json.load(f)

    results = {}
    for col, label in SERIES.items():
        print(f"Validating {label}", flush=True)
        results[label] = validate_one(df, col, label)

    meta = {
        "dataset": meta_in.get("source", "SALTLoad, Faridpur, Bangladesh (CC BY 4.0), DOI 10.17632/vgmxfs4yk9.2"),
        "feeder": meta_in.get("feeder"),
        "data_from": str(df.time.iloc[0].date()), "data_to": str(df.time.iloc[-1].date()),
        "test_start": TEST_START, "retrain_months": RETRAIN_MONTHS,
        "epochs": int(fl.EPOCHS), "quick_run": bool(a.quick),
        "inputs_stop_days_before": 3,
        "generated": pd.Timestamp.now(tz="Asia/Kolkata").strftime("%d %b %Y, %H:%M IST"),
    }
    with open("validation_results.json", "w") as f:
        json.dump({"meta": meta, "series": results}, f, indent=1)
    print("Saved validation_results.json")
    for label, r in results.items():
        print(f"{label}: error {r['mae_pct']}% of mean load, vs best baseline {r['vs_best_baseline_pct']:+}%, "
              f"coverage {r['coverage_pct']}%")


if __name__ == "__main__":
    main()
