"""Build dashboard.html from live_forecast.csv and open it in the browser.

Run after live_forecast.py:  python dashboard.py
Needs: pandas, matplotlib
"""
import base64
import io
import webbrowser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

# From your 273-day battery simulation. Update these if you rerun it.
SAVINGS = {"Basic\nbattery": 43472, "Night\ntimer": 139073, "P10\nforecast": 142249,
           "P50\nforecast": 160121, "Perfect\n(reference)": 174250}


def picture(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def band_chart(d, name, unit, color):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.fill_between(d.index, d[f"{name}_p10"], d[f"{name}_p90"], color=color, alpha=0.25,
                    label="P10 to P90 range")
    ax.plot(d.index, d[f"{name}_p50"], color=color, lw=2.5, label="Expected (P50)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_xlabel("Indian time")
    ax.set_ylabel(unit)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    return picture(fig)


def savings_chart():
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars = ax.bar(list(SAVINGS), list(SAVINGS.values()),
                  color=["#999", "#999", "#4682b4", "#4682b4", "#ccc"])
    ax.bar_label(bars, labels=[f"{v:,}" for v in SAVINGS.values()])
    ax.set_ylabel("Rupees saved vs no battery")
    ax.margins(y=0.12)
    return picture(fig)


def main():
    d = pd.read_csv("live_forecast.csv", index_col=0, parse_dates=True)
    date = d.index[len(d) // 2].strftime("%d %B %Y")
    cards = [
        ("Peak sunlight", f"{d.ghi_p50.max():.0f} W/m&sup2;"),
        ("Sunlight energy in the day", f"{d.ghi_p50.sum() / 1000:.1f} kWh/m&sup2;"),
        ("Average wind", f"{d.wind_p50.mean():.1f} m/s"),
        ("Highest wind", f"{d.wind_p50.max():.1f} m/s"),
    ]
    cards_html = "".join(f'<div class="card"><span>{k}</span><b>{v}</b></div>' for k, v in cards)
    table = d.rename_axis(None).to_html(border=0)
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>GridFlex dashboard</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;background:#f3f5f8;margin:0;padding:24px;color:#222}}
.row{{display:flex;flex-wrap:wrap;gap:16px;margin-bottom:16px}}
.card,.panel{{background:#fff;border-radius:10px;padding:16px;box-shadow:0 1px 4px #0002}}
.card{{flex:1;min-width:170px}} .card span{{display:block;color:#666}} .card b{{font-size:26px}}
.panel{{flex:1;min-width:420px}} img{{width:100%}} table{{width:100%;text-align:right}}
</style></head><body>
<h1>GridFlex: forecast for {date}</h1>
<div class="row">{cards_html}</div>
<div class="row">
<div class="panel"><h3>Sunlight</h3>{band_chart(d, "ghi", "W/m²", "#e69500")}</div>
<div class="panel"><h3>Wind speed</h3>{band_chart(d, "wind", "m/s", "#2a7ab0")}</div>
</div>
<div class="row">
<div class="panel"><h3>Battery savings (simulated, 273 past days)</h3>{savings_chart()}</div>
<div class="panel"><h3>Model accuracy in past tests</h3>
<p>Average error compared with uncorrected ECMWF (lower is better):</p>
<table><tr><th></th><th>Our model</th><th>ECMWF</th></tr>
<tr><td>Sunlight, daylight (W/m&sup2;)</td><td>56</td><td>63</td></tr>
<tr><td>Wind (m/s)</td><td>1.22</td><td>1.38</td></tr></table>
<p>Tested against NASA estimates, not site sensors. Battery size, load and tariffs are examples.</p></div>
</div>
<div class="panel"><details><summary>Hourly values</summary>{table}</details></div>
</body></html>"""
    page = Path("dashboard.html").resolve()
    page.write_text(html, encoding="utf-8")
    print("Saved", page)
    webbrowser.open(page.as_uri())


if __name__ == "__main__":
    main()