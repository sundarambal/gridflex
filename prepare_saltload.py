"""Turn ONE feeder of the SALTLoad download into saltload_hourly.csv, for validation only.

Your simulated MG1, MG2, MG3 and total (make_load_data.py) are NOT touched by this.

Run:  python prepare_saltload.py
In:   the CSV file of one feeder from Mendeley Data (DOI 10.17632/vgmxfs4yk9.2)
Out:  saltload_hourly.csv   hourly kW of that feeder, plus temperature and calendar flags
      saltload_meta.json    which feeder was used (read by validate_lstm.py)

Before the first run
  1. Put the downloaded CSV files in a folder, for example data/saltload/ (do not commit it).
  2. Set FEEDER_NUMBER and FEEDER_FILE below. Use the "final curated" version of the file.
  3. Run the script. It prints the columns it picked. If it picked a wrong column or the
     units look wrong, set POWER_COL, TIME_COL, TEMP_COL or UNIT_SCALE and run again.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

# ---- settings you may need to change -------------------------------------------------
RAW_DIR = "data/saltload"
FEEDER_NUMBER = 1                  # feeders 1, 2, 4, 5 and 6 cover Aug 2021 to May 2026
FEEDER_FILE = ""                   # for example "data/saltload/feeder1_final.csv"
TIME_COL = None      # for example "Timestamp"; None = detect a column with "time" or "date" in its name
POWER_COL = None     # for example "Active Power (kW)"; None = detect
TEMP_COL = None      # for example "Temperature"; None = detect a column with "temp" in its name
UNIT_SCALE = 1.0     # multiply power by this to get kW (use 0.001 if the column is in watts)
STEP_MIN = 5         # time step of the raw data, in minutes
TEMP_UNIT = "C"      # "C" or "F"
# --------------------------------------------------------------------------------------

SOURCE = ("SALTLoad, Saltha Palli Bidyut Samity, Faridpur, Bangladesh. "
          "Sazid, Rahman, Islam, Nur (2026), Mendeley Data, CC BY 4.0, DOI 10.17632/vgmxfs4yk9.2")


def find(cols, *words, exclude=()):
    for c in cols:
        low = str(c).lower()
        if all(w in low for w in words) and not any(x in low for x in exclude):
            return c
    return None


def read_feeder(path):
    df = pd.read_csv(path, low_memory=False)
    cols = list(df.columns)
    tcol = TIME_COL or find(cols, "time") or find(cols, "date")
    if tcol is None:
        raise SystemExit(f"{path}: no time column found. Columns are: {cols}\nSet TIME_COL.")
    df[tcol] = pd.to_datetime(df[tcol], errors="coerce")
    df = df.dropna(subset=[tcol]).sort_values(tcol).drop_duplicates(tcol).set_index(tcol)

    pcol = POWER_COL or find(cols, "active", "power") or find(cols, "kw", exclude=("kwh",)) \
        or find(cols, "power", exclude=("factor", "reactive", "apparent"))
    if pcol is not None:
        p = pd.to_numeric(df[pcol], errors="coerce") * UNIT_SCALE
        how = f"power column '{pcol}'"
    else:
        ecol = find(cols, "active", "energy", exclude=("reactive",))
        if ecol is None:
            raise SystemExit(f"{path}: no power or active energy column found. Columns are: {cols}\n"
                             "Set POWER_COL.")
        e = pd.to_numeric(df[ecol], errors="coerce")
        # cumulative meter reading in kWh: the difference over one step, turned into kW
        p = e.diff().where(lambda s: s >= 0) * (60.0 / STEP_MIN) * UNIT_SCALE
        how = f"energy column '{ecol}' (difference per step, assumed cumulative kWh)"
    print(f"time column '{tcol}', using {how}")
    print(f"range {p.min():.2f} to {p.max():.2f} kW, median {p.median():.2f} kW "
          f"(check that these look like kW)")
    return df, p.astype(float)


def hourly_mean(p, min_share=0.75):
    """Average power per hour; an hour with too few readings stays empty."""
    per_hour = 60 // STEP_MIN
    g = p.resample("1h")
    out = g.mean()
    out[g.count() < per_hour * min_share] = np.nan
    return out


def fill_gaps(s):
    """Fill empty hours, return the filled series and a flag that marks the filled hours."""
    flag = s.isna()
    f = s.interpolate(limit=3, limit_area="inside")
    f = f.fillna(s.shift(168)).fillna(s.shift(24))
    f = f.fillna(f.groupby([f.index.dayofweek, f.index.hour]).transform("median"))
    return f.ffill().bfill(), flag


def main():
    if not FEEDER_FILE or not os.path.exists(FEEDER_FILE):
        print("Set FEEDER_FILE at the top of this script to the CSV of one feeder.")
        print(f"CSV files found under {RAW_DIR}:")
        for f in sorted(glob.glob(os.path.join(RAW_DIR, "**", "*.csv"), recursive=True)):
            print("  ", f)
        sys.exit(1)

    df, p = read_feeder(FEEDER_FILE)
    hourly = hourly_mean(p)
    start, end = hourly.first_valid_index(), hourly.last_valid_index()
    first_day = start.normalize() + pd.Timedelta(days=1 if start != start.normalize() else 0)
    idx = pd.date_range(first_day, end.normalize() + pd.Timedelta(hours=23), freq="1h")

    f, flag = fill_gaps(hourly.reindex(idx))
    out = pd.DataFrame(index=idx)
    out["feeder_kw"] = f.clip(lower=0).round(3)
    out["filled"] = flag.reindex(idx).fillna(True).astype(int)

    cols = list(df.columns)
    tcol = TEMP_COL or find(cols, "temp")
    if tcol is None:
        raise SystemExit(f"No temperature column found. Columns are: {cols}\nSet TEMP_COL.")
    temp = pd.to_numeric(df[tcol], errors="coerce").resample("1h").mean()
    if TEMP_UNIT.upper() == "F":
        temp = (temp - 32) * 5 / 9
    out["temp_c"] = temp.reindex(idx).interpolate(limit=6).ffill().bfill().round(1)
    print(f"temperature column '{tcol}': {out.temp_c.min():.1f} to {out.temp_c.max():.1f} C")

    # Calendar flags (the dataset has weekday, weekend, public holiday and festival annotations)
    flag_cols = [c for c in cols if any(w in str(c).lower() for w in ("holiday", "festival", "weekend"))]
    if flag_cols:
        cal = df[flag_cols].apply(lambda c: pd.to_numeric(c, errors="coerce").fillna(0) > 0)
        day_flag = cal.any(axis=1).resample("1D").max().reindex(out.index.normalize()).fillna(False)
        out["holiday"] = day_flag.astype(int).values
        print(f"calendar flags used: {flag_cols}")
    else:
        out["holiday"] = out.index.dayofweek.isin([4, 5]).astype(int)   # Friday and Saturday
        print("No holiday or weekend columns found: using Friday and Saturday as the weekend, no public holidays.")
    out["vacation"] = 0

    out.index.name = "time"
    out = out[["temp_c", "holiday", "vacation", "feeder_kw", "filled"]]
    out.to_csv("saltload_hourly.csv", date_format="%Y-%m-%d %H:%M")

    with open("saltload_meta.json", "w") as fh:
        json.dump({"source": SOURCE, "feeder": FEEDER_NUMBER}, fh)

    print(f"\nSaved saltload_hourly.csv: {idx[0]} to {idx[-1]}, {len(out)} hours")
    print(f"Filled-in hours: {out.filled.mean() * 100:.1f}% (these are not scored in the validation)")


if __name__ == "__main__":
    main()
