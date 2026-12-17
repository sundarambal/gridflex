"""Day-ahead load forecast with an LSTM (P10 / P50 / P90).

Run:  python forecast_load_lstm.py      (after make_load_data.py)
Out:  load_forecast_lstm.csv   today + 2 days, hourly, same columns as load_forecast.csv
      load_accuracy_lstm.csv   test results

The LSTM reads the past 7 days (ending 3 days before the target day),
then steps through the 24 hours of the target day.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

SERIES = {"mg1_kw": "MG1", "mg2_kw": "MG2", "mg3_kw": "MG3", "total_kw": "TOTAL"}
TEST_MONTHS = 12
RETRAIN_EVERY = 3       # months (retraining monthly is much slower)
EPOCHS = 60
HIDDEN = 48
Q = torch.tensor([0.1, 0.5, 0.9])


def build(df, col, scale):
    """One sample per day: encoder input, decoder input, target."""
    n = len(df) // 24
    hour = df.time.dt.hour.values
    weekday = df.time.dt.dayofweek.values
    calendar = np.column_stack([
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * weekday / 7), np.cos(2 * np.pi * weekday / 7),
        df.holiday, df.vacation, (df.temp_c - 27) / 5])
    load = df[col] / scale
    lag_week = load.shift(168)
    avg4 = sum(load.shift(168 * k) for k in range(1, 5)) / 4     # typical value for this hour

    past = np.column_stack([load.fillna(0), calendar]).reshape(n, 24, -1)
    ahead = np.column_stack([calendar, lag_week, avg4, load.shift(72)]).reshape(n, 24, -1)
    # The network learns the difference from the 4-week average
    target = (load - avg4).values.reshape(n, 24)
    base = avg4.values.reshape(n, 24)

    first = 28                                   # need 4 weeks of history
    enc = np.stack([past[d - 9:d - 2].reshape(168, -1) for d in range(first, n)])
    tens = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    return tens(enc), tens(ahead[first:]), tens(target[first:]), base[first:], first


class Net(nn.Module):
    def __init__(self, n_past, n_ahead):
        super().__init__()
        self.encoder = nn.LSTM(n_past, HIDDEN, batch_first=True)
        self.decoder = nn.LSTM(n_ahead, HIDDEN, batch_first=True)
        self.head = nn.Sequential(nn.Linear(HIDDEN, 32), nn.ReLU(), nn.Linear(32, 3))

    def forward(self, past, ahead):
        _, state = self.encoder(past)
        out, _ = self.decoder(ahead, state)
        return self.head(out)                     # (days, 24 hours, 3 quantiles)


def pinball(pred, y):
    e = y.unsqueeze(-1) - pred
    return torch.maximum(Q * e, (Q - 1) * e).mean()


def train_predict(enc, ahead, y, train, test):
    torch.manual_seed(0)
    model = Net(enc.shape[2], ahead.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=0.008)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    idx = torch.tensor(np.where(train)[0])
    for _ in range(EPOCHS):
        for batch in idx[torch.randperm(len(idx))].split(32):
            opt.zero_grad()
            pinball(model(enc[batch], ahead[batch]), y[batch]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    with torch.no_grad():
        t = torch.tensor(np.where(test)[0])
        return np.sort(model(enc[t], ahead[t]).numpy(), axis=2)


def widening(past):
    """How much to widen P10-P90, from the last 60 days of errors."""
    past = past.tail(60 * 24)
    if len(past) == 0:
        return 0.0
    miss = np.maximum(past.p10 - past.y, past.y - past.p90)
    return float(np.quantile(miss, 0.8))


def main():
    torch.set_num_threads(2)
    df = pd.read_csv("load_data.csv", parse_dates=["time"])
    future_rows = df.total_kw.isna()
    last_day = df.time[~future_rows].max().normalize()
    first_test = last_day.replace(day=1) - pd.DateOffset(months=TEST_MONTHS - 1)

    forecasts, accuracy = [], []
    for col, name in SERIES.items():
        print("Training", name, "...", flush=True)
        scale = df[col][df.time < first_test].max()     # scale from training period only
        enc, ahead, y, base, first = build(df, col, scale)
        times = df.time.values[first * 24:].reshape(-1, 24)
        day = pd.DatetimeIndex(times[:, 0])
        actual = df[col].values[first * 24:].reshape(-1, 24)
        future = day > last_day

        done = []
        for start in pd.date_range(first_test, last_day, freq=f"{RETRAIN_EVERY}MS"):
            train = np.asarray(~future & (day < start))
            test = np.asarray(~future & (day >= start) &
                              (day < start + pd.DateOffset(months=RETRAIN_EVERY)))
            p = (train_predict(enc, ahead, y, train, test) + base[test][:, :, None]) * scale
            part = pd.DataFrame({"y": actual[test].ravel(), "p10": p[:, :, 0].ravel(),
                                 "p50": p[:, :, 1].ravel(), "p90": p[:, :, 2].ravel()})
            w = widening(pd.concat(done)) if done else 0.0
            part["c10"], part["c90"] = part.p10 - w, part.p90 + w
            done.append(part)
        t = pd.concat(done).iloc[60 * 24:]              # same test hours as forecast_load.py
        err = (t.p50 - t.y).abs().mean()
        accuracy.append({"microgrid": name,
                         "model_error_kw": round(err, 2),
                         "error_pct_of_mean_load": round(100 * err / t.y.mean(), 1),
                         "p10_p90_coverage_pct": round(100 * ((t.y >= t.c10) & (t.y <= t.c90)).mean(), 1)})

        # Forecast today and the next 2 days
        train, test = np.asarray(~future), np.asarray(future)
        p = (train_predict(enc, ahead, y, train, test) + base[test][:, :, None]) * scale
        w = widening(pd.concat(done))
        p10, p50, p90 = p[:, :, 0].ravel(), p[:, :, 1].ravel(), p[:, :, 2].ravel()
        forecasts.append(pd.DataFrame({
            "time": times[test].ravel(), "microgrid": name,
            "load_p10_kw": np.clip(np.minimum(p10 - w, p50), 0, None).round(2),
            "load_p50_kw": p50.round(2),
            "load_p90_kw": np.maximum(p90 + w, p50).round(2)}))

    pd.concat(forecasts).to_csv("load_forecast_lstm.csv", index=False,
                                date_format="%Y-%m-%d %H:%M")
    acc = pd.DataFrame(accuracy)
    acc.to_csv("load_accuracy_lstm.csv", index=False)
    print("\nLSTM test results (on SIMULATED data)")
    print(acc.to_string(index=False))
    print("Saved load_forecast_lstm.csv, load_accuracy_lstm.csv")


if __name__ == "__main__":
    main()
