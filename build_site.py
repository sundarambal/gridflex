"""Turn the forecast CSV files into a website: site/index.html

Run:  python build_site.py   (after forecast_load_lstm.py)

The Validation tab is built from validation_results.json, which validate_lstm.py makes.
That test is slow, so run it on your computer and commit the JSON file. If the file is
missing, the page simply has no Validation tab (no numbers are invented).
"""
import html
import json
import os

import pandas as pd

NAMES = ["TOTAL", "MG1", "MG2", "MG3"]

df = pd.read_csv("load_forecast_lstm.csv")
acc = pd.read_csv("load_accuracy_lstm.csv").set_index("microgrid")

data = {}
for name in NAMES:
    d = df[df.microgrid == name].sort_values("time")
    data[name] = {
        "times": d.time.tolist(),
        "p10": d.load_p10_kw.tolist(),
        "p50": d.load_p50_kw.tolist(),
        "p90": d.load_p90_kw.tolist(),
        "error": float(acc.loc[name, "model_error_kw"]),
        "error_pct": float(acc.loc[name, "error_pct_of_mean_load"]),
        "coverage": float(acc.loc[name, "p10_p90_coverage_pct"]),
    }

updated = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%d %b %Y, %H:%M IST")

# ---- Validation tab (real-data test) ---------------------------------------------------
VAL = None
if os.path.exists("validation_results.json"):
    with open("validation_results.json", encoding="utf-8") as f:
        VAL = json.load(f)


def esc(x):
    return html.escape(str(x))


def card(label, value):
    return f'<div class="card">{esc(label)}<b>{esc(value)}</b></div>'


def val_sections(v):
    """Numbers are written into the HTML, so they show even without JavaScript."""
    meta, top, bottom = v["meta"], [], []
    first = next(iter(v["series"]))
    for name, r in v["series"].items():
        gap = r["vs_best_baseline_pct"]
        gap_card = (card("Better than best baseline by", f"{gap:.1f}%") if gap >= 0
                    else card("Worse than best baseline by", f"{-gap:.1f}%"))
        base = ", ".join(f"{k.lower()} {x:.1f}%" for k, x in r["baselines_mae_pct"].items())
        top.append(
            f'<div class="vsec" data-name="{esc(name)}"{"" if name == first else " hidden"}>'
            '<div class="cards">'
            + card("Average error", f"{r['mae_pct']:.1f}%") + gap_card
            + card("P10 to P90 coverage", f"{r['coverage_pct']:.0f}%")
            + card("Peak-hour error", f"{r['peak_hour_err_kw']:.1f} kW")
            + '</div>'
            f'<p class="note">Average error is the mean absolute error as a share of the mean load '
            f'({r["mean_load_kw"]:.1f} kW). Baselines, same measure: {esc(base)}.</p></div>')
        wd = r["worst_day"]
        extra = " It was a holiday or weekend day." if wd["holiday"] else ""
        if wd["filled_hours"]:
            extra += f' {wd["filled_hours"]} of its hours were filled-in values.'
        bottom.append(
            f'<div class="vsec" data-name="{esc(name)}"{"" if name == first else " hidden"}>'
            f'<div class="box"><b>Worst test day: {esc(wd["date"])}.</b> Error {wd["mae_pct"]:.1f}% of mean load.'
            f'{esc(extra)}</div>'
            f'<p class="note">Scored on {r["test_days"]} test days; {r["test_hours_scored_pct"]:.0f}% of test hours '
            f'were real readings. The rest were filled-in values and are not scored.</p></div>')
    return "".join(top), "".join(bottom)


def val_labels(v):
    n = v["meta"].get("feeder")
    return {k: (f"Real feeder {n}" if n else "Real feeder") for k in v["series"]}


if VAL:
    vtop, vbot = val_sections(VAL)
    m = VAL["meta"]
    vnote = (f'Check of the forecasting method on one real feeder: {esc(m["dataset"])}. '
             'The MG1, MG2, MG3 and whole-system tabs use simulated data and are not part of this test. '
             f'Trained on data before {esc(m["test_start"])}, '
             f'tested after it, re-trained every {m["retrain_months"]} months. '
             f'The model sees data only up to {m["inputs_stop_days_before"]} days before the day it forecasts. '
             'This is a South Asian feeder dataset, not a Tamil Nadu result. '
             + ('QUICK RUN with few training epochs: do not use these numbers. ' if m.get("quick_run") else '')
             + f'Results made {esc(m["generated"])}.')
else:
    vtop = vbot = vnote = ""

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GridFlex load forecast</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.js"></script>
<style>
  body { font-family: system-ui, Arial, sans-serif; margin: 0; background: #f7f9f9; color: #16282b; }
  main { max-width: 900px; margin: auto; padding: 16px; }
  h1 { margin-bottom: 4px; }
  .note { color: #5a6b6e; margin-top: 0; }
  [hidden] { display: none !important; }
  button { padding: 8px 18px; margin: 0 6px 6px 0; border: 1px solid #0b5563; border-radius: 6px;
           background: white; color: #0b5563; cursor: pointer; }
  button.on { background: #0b5563; color: white; }
  select { padding: 7px 10px; border: 1px solid #0b5563; border-radius: 6px; background: white; color: #0b5563; }
  .cards { display: flex; gap: 10px; flex-wrap: wrap; margin: 10px 0; }
  .card { flex: 1; min-width: 150px; background: white; border: 1px solid #dde5e6; border-radius: 8px; padding: 12px; }
  .card b { display: block; font-size: 22px; }
  .box { background: white; border: 1px solid #dde5e6; border-radius: 8px; padding: 12px; margin-bottom: 10px; }
  .chart { height: 360px; }
  .chart.small { height: 240px; }
  h2 { font-size: 16px; margin: 14px 0 6px; }
  table { border-collapse: collapse; width: 100%; }
  th, td { border-bottom: 1px solid #dde5e6; padding: 6px; text-align: right; }
  th:first-child, td:first-child { text-align: left; }
</style>
</head>
<body>
<main>
  <h1>GridFlex day-ahead load forecast</h1>
  <div id="buttons"></div>
  <div id="loadview">
  <p class="note">Next 24 hours: <b id="window"></b>. Last updated __UPDATED__. Simulated load data.</p>
  <div class="cards">
    <div class="card">Peak load<b id="peak"></b></div>
    <div class="card">Peak time<b id="when"></b></div>
    <div class="card">Energy in 24 hours<b id="energy"></b></div>
    <div class="card">Average test error<b id="error"></b></div>
  </div>
  <div class="box"><div class="chart"><canvas id="chart"></canvas></div></div>
  <p class="note" id="explain"></p>
  <div class="box">
    <table>
      <thead><tr><th>Time (IST)</th><th>Low, P10 (kW)</th><th>Expected, P50 (kW)</th><th>High, P90 (kW)</th></tr></thead>
      <tbody id="rows"></tbody>
    </table>
  </div>
  </div>
  <div id="valview" hidden>
    <p class="note">__VNOTE__</p>
    <p id="vpick" hidden><label for="vseries">Show: </label><select id="vseries"></select></p>
    <div id="vtop">__VTOP__</div>
    <h2>Forecast vs actual, one test day</h2>
    <div><button id="dtyp" class="on">Typical day</button><button id="dworst">Worst day</button>
      <span class="note" id="vdaynote"></span></div>
    <div class="box"><div class="chart"><canvas id="vchart"></canvas></div></div>
    <h2>Error by hour of day</h2>
    <div class="box"><div class="chart small"><canvas id="hchart"></canvas></div></div>
    <div id="vbot">__VBOT__</div>
  </div>
</main>
<script>
const DATA = __DATA__;
const VAL = __VAL__;
const VLABELS = __VLABELS__;
let chart;
const labels = {TOTAL: "Whole system", MG1: "MG1", MG2: "MG2", MG3: "MG3"};

function set(id, text) { document.getElementById(id).textContent = text; }

let current = "TOTAL";

function label(t) {                               // "2026-12-14 17:00" -> "Mon 17:00"
  const day = new Date(t.slice(0, 10) + "T00:00:00Z")
    .toLocaleDateString("en-GB", { weekday: "short", timeZone: "UTC" });
  return day + " " + t.slice(11);
}

function next24(all) {
  // Current time in India, whatever the viewer's own time zone is
  const now = new Date(Date.now() + 5.5 * 3600 * 1000).toISOString().slice(0, 13).replace("T", " ");
  const start = all.times.findIndex(t => t.slice(0, 13) >= now);
  if (start < 0) return null;
  const cut = a => a.slice(start, start + 25);    // this hour to the same hour tomorrow
  return { ...all, hours: cut(all.times).map(label), p10: cut(all.p10), p50: cut(all.p50), p90: cut(all.p90) };
}

function setActive(name) {
  document.querySelectorAll("#buttons button").forEach(b => b.classList.toggle("on", b.dataset.name === name));
}

function show(name) {
  current = name;
  document.getElementById("loadview").hidden = false;
  document.getElementById("valview").hidden = true;
  setActive(name);
  const d = next24(DATA[name]);
  if (!d) { set("window", "forecast is out of date"); return; }
  set("window", d.hours[0] + " to " + d.hours[d.hours.length - 1]);
  const peak = Math.max(...d.p50);
  set("peak", peak.toFixed(1) + " kW");
  set("when", d.hours[d.p50.indexOf(peak)]);
  set("energy", d.p50.slice(0, 24).reduce((a, b) => a + b, 0).toFixed(0) + " kWh");
  set("error", d.error.toFixed(2) + " kW (" + d.error_pct + "%)");
  set("explain", "In testing, the real value fell between P10 and P90 " + d.coverage + "% of the time.");
  document.getElementById("rows").innerHTML = d.hours.map((h, i) =>
    `<tr><td>${h}</td><td>${d.p10[i].toFixed(1)}</td><td>${d.p50[i].toFixed(1)}</td><td>${d.p90[i].toFixed(1)}</td></tr>`).join("");

  if (typeof Chart === "undefined") return;      // the table still works without the chart library
  if (chart) chart.destroy();
  chart = new Chart(document.getElementById("chart"), {
    type: "line",
    data: { labels: d.hours, datasets: [
      { label: "P10", data: d.p10, borderWidth: 0, pointRadius: 0 },
      { label: "P90", data: d.p90, borderWidth: 0, pointRadius: 0, fill: "-1", backgroundColor: "rgba(11,85,99,0.18)" },
      { label: "Expected (P50)", data: d.p50, borderColor: "#0b5563", backgroundColor: "#0b5563", pointRadius: 2 }
    ]},
    options: { maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
               scales: { y: { beginAtZero: true, title: { display: true, text: "kW" } } } }
  });
}

// ---- Validation tab ----
let vchart, hchart, vname = VAL ? Object.keys(VAL.series)[0] : "", vday = "typical_day";

function drawVal() {
  document.querySelectorAll(".vsec").forEach(e => { e.hidden = e.dataset.name !== vname; });
  const r = VAL.series[vname], d = r[vday];
  set("vdaynote", d.date + ", error " + d.mae_pct + "% of mean load");
  document.getElementById("dtyp").classList.toggle("on", vday === "typical_day");
  document.getElementById("dworst").classList.toggle("on", vday === "worst_day");
  if (typeof Chart === "undefined") return;
  if (vchart) vchart.destroy();
  vchart = new Chart(document.getElementById("vchart"), {
    type: "line",
    data: { labels: d.hours, datasets: [
      { label: "P10", data: d.p10, borderWidth: 0, pointRadius: 0 },
      { label: "P10 to P90", data: d.p90, borderWidth: 0, pointRadius: 0, fill: "-1", backgroundColor: "rgba(11,85,99,0.18)" },
      { label: "Forecast (P50)", data: d.p50, borderColor: "#0b5563", backgroundColor: "#0b5563", pointRadius: 0, tension: 0.3 },
      { label: "Actual", data: d.actual, borderColor: "#d9700f", backgroundColor: "#d9700f", borderDash: [2, 3], pointRadius: 0, tension: 0.3 }
    ]},
    options: { maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
               plugins: { legend: { labels: { filter: i => i.text !== "P10" } } },
               scales: { y: { beginAtZero: true, title: { display: true, text: "kW" } } } }
  });
  if (hchart) hchart.destroy();
  const mx = Math.max(...r.by_hour_mae_pct);
  hchart = new Chart(document.getElementById("hchart"), {
    type: "bar",
    data: { labels: d.hours, datasets: [{ label: "Error, % of mean load", data: r.by_hour_mae_pct,
      backgroundColor: r.by_hour_mae_pct.map(v => v === mx ? "#0b5563" : "rgba(135,135,135,0.5)"), borderRadius: 3 }] },
    options: { maintainAspectRatio: false, plugins: { legend: { display: false } },
               scales: { y: { beginAtZero: true, title: { display: true, text: "error, % of mean load" } } } }
  });
}

function showVal() {
  current = "VALIDATION";
  document.getElementById("loadview").hidden = true;
  document.getElementById("valview").hidden = false;
  setActive("VALIDATION");
  drawVal();
}

for (const name of Object.keys(DATA)) {
  const b = document.createElement("button");
  b.textContent = labels[name];
  b.dataset.name = name;
  b.onclick = () => show(name);
  document.getElementById("buttons").appendChild(b);
}
if (VAL) {
  const b = document.createElement("button");
  b.textContent = "Validation";
  b.dataset.name = "VALIDATION";
  b.onclick = showVal;
  document.getElementById("buttons").appendChild(b);
  const sel = document.getElementById("vseries");
  for (const k of Object.keys(VAL.series)) {
    const o = document.createElement("option");
    o.value = k; o.textContent = VLABELS[k] || k;
    sel.appendChild(o);
  }
  document.getElementById("vpick").hidden = Object.keys(VAL.series).length < 2;
  sel.onchange = () => { vname = sel.value; drawVal(); };
  document.getElementById("dtyp").onclick = () => { vday = "typical_day"; drawVal(); };
  document.getElementById("dworst").onclick = () => { vday = "worst_day"; drawVal(); };
}
show("TOTAL");

// Move the window forward when the hour changes (only on the forecast views)
let hourNow = new Date().getHours();
setInterval(() => {
  if (current !== "VALIDATION" && new Date().getHours() !== hourNow) location.reload();
}, 60000);
</script>
</body>
</html>
"""

html_out = (PAGE.replace("__UPDATED__", updated)
                .replace("__DATA__", json.dumps(data))
                .replace("__VAL__", json.dumps(VAL))
                .replace("__VLABELS__", json.dumps(val_labels(VAL) if VAL else {}))
                .replace("__VNOTE__", vnote)
                .replace("__VTOP__", vtop)
                .replace("__VBOT__", vbot))
os.makedirs("site", exist_ok=True)
with open("site/index.html", "w", encoding="utf-8") as f:
    f.write(html_out)
print("Saved site/index.html" + (" (with Validation tab)" if VAL else " (no validation_results.json, so no Validation tab)"))
