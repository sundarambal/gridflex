"""Build dashboard.html (interactive) from live_forecast.csv and live_meta.json.

Run after live_forecast.py:  python dashboard.py
Needs: pandas only. The page itself needs no internet.
"""
import json
import os
import webbrowser
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

# Average error in the past tests (our model vs uncorrected ECMWF). Update if you retest.
TEST_ERROR = {"ghi": ["56 W/m²", "ECMWF alone: 63"], "wind": ["1.22 m/s", "ECMWF alone: 1.38"]}

TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GridFlex weather forecast</title>
<style>
*{box-sizing:border-box}
body{font-family:Segoe UI,Arial,sans-serif;background:#f6f8f8;padding:28px;color:#16302f;max-width:1400px;margin:auto}
h1{font-size:40px;margin:0 0 6px} .sub{color:#4a5d5c;margin:0 0 16px;font-size:17px}
.banner{border-radius:8px;padding:12px 16px;margin-bottom:14px;display:none;font-size:16px}
.bad{background:#fde8e8;color:#8a1f1f;border:1px solid #f1b5b5} .warn{background:#fff4d6;color:#6b4e00;border:1px solid #f0d58a}
.tabs{display:flex;gap:10px;margin-bottom:18px}
.tabs button{font:inherit;font-size:17px;padding:10px 26px;border:1px solid #0b5563;border-radius:8px;background:#fff;color:#0b5563;cursor:pointer}
.tabs button.on{background:#0b5563;color:#fff}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px;margin-bottom:18px}
.card,.panel{background:#fff;border:1px solid #dfe7e7;border-radius:10px;padding:18px}
.card span{display:block;font-size:18px;margin-bottom:6px} .card b{font-size:32px} .card small{display:block;color:#667;margin-top:4px}
.panel{margin-bottom:18px} .panel h3{margin:0 0 10px}
#chart{position:relative} svg{width:100%;height:auto;display:block}
#tip{position:absolute;pointer-events:none;background:#222;color:#fff;border-radius:6px;padding:8px 10px;font-size:14px;line-height:1.5;display:none;white-space:nowrap}
.legend{display:flex;gap:20px;justify-content:center;font-size:14px;margin-bottom:6px}
.legend i{display:inline-block;width:34px;height:12px;vertical-align:middle;margin-right:6px}
table{width:100%;border-collapse:collapse;text-align:right} td,th{padding:4px 8px;border-bottom:1px solid #eef} td:first-child,th:first-child{text-align:left}
.note{color:#556;font-size:14px;line-height:1.5}
</style></head><body>
<h1>GridFlex day-ahead weather forecast</h1>
<p class="sub">Next 24 hours in 15-minute steps: <b id="range"></b>. Issued __ISSUED__ IST, refreshed every 3 hours.</p>
<div id="b_src" class="banner bad"></div>
<div id="b_old" class="banner bad"></div>
<div id="b_age" class="banner warn"></div>
<div class="tabs"><button id="t_ghi" class="on">Sunlight</button><button id="t_wind">Wind (50 m)</button></div>
<div class="cards" id="cards"></div>
<div class="panel">
 <div class="legend"><span><i style="background:#cfdcdf"></i>P10 to P90 range</span><span><i style="background:#0b5563"></i>Expected (P50)</span><span><i style="background:#c0392b;height:3px"></i>Now</span></div>
 <div id="chart"><div id="tip"></div></div>
 <p class="note">Values every 15 minutes are interpolated from hourly forecasts. Fast cloud changes inside an hour are not forecast, and the P10 to P90 range does not include that short-term variation.</p>
</div>
<div class="panel"><h3>How accurate was it in past tests?</h3>
 <table><tr><th>Average error (lower is better)</th><th>Our model</th><th>ECMWF alone</th></tr>
 <tr><td>Sunlight, daylight hours</td><td>56 W/m²</td><td>63 W/m²</td></tr>
 <tr><td>Wind speed at 50 m</td><td>1.22 m/s</td><td>1.38 m/s</td></tr></table>
 <p class="note"><b>Method.</b> ECMWF IFS forecasts made 24 hours ahead (Open-Meteo archive) were corrected with gradient boosting.
 The reference data is NASA POWER hourly (sunlight: ALLSKY_SFC_SW_DWN; wind: WS50M, 50 m above ground). For each of the last 12 months the model was
 trained only on earlier data (ending at least 24 hours before that month) and then tested on that month. No random shuffling.</p>
 <p class="note"><b>Limits.</b> NASA values are satellite and model estimates, not measurements at the site, so these results show agreement with NASA, not with the site.
 The improvement over ECMWF alone is about 11 to 12 percent. The P10 to P90 range is widened separately for each 3-hour block of the day so that about 80 percent of past test hours fall inside it.
 The forecast is made from the latest ECMWF run but the correction was learned on 24-hour-ahead forecasts, so accuracy at shorter lead times may differ.</p>
</div>
<div class="panel"><details><summary>Values for every 15 minutes</summary>__TABLE__</details></div>
<script>
const DATA = __DATA__, ERR = __ERR__, STEP_H = __STEPH__, META = __META__, BUILT = __BUILT__;
const CFG = {ghi:{unit:"W/m²"}, wind:{unit:"m/s at 50 m"}};
let cur = "ghi";
const W=1000,H=430,ML=60,MR=20,MT=15,MB=70, col="#0b5563";
function niceMax(v){const p=Math.pow(10,Math.floor(Math.log10(v/4)));for(const m of [1,2,5,10]){if(v/(m*p)<=5)return {max:Math.ceil(v/(m*p))*m*p,step:m*p};}return {max:v,step:v/5};}
const fmt=v=>v>=100?v.toFixed(0):v.toFixed(1);
function cards(){
 const k=cur,p50=DATA.map(r=>r[k+"_p50"]),mx=Math.max(...p50),at=DATA[p50.indexOf(mx)].t, e=ERR[k];
 const c = k==="ghi" ?
  [["Peak sunlight",fmt(mx)+" W/m²",""],["Peak time",at,""],
   ["Sunlight energy in 24 hours",(p50.reduce((a,b)=>a+b,0)*STEP_H/1000).toFixed(1)+" kWh/m²",""],["Average test error",e[0],e[1]]] :
  [["Highest wind (50 m)",fmt(mx)+" m/s",""],["Time of highest wind",at,""],
   ["Average wind (50 m)",(p50.reduce((a,b)=>a+b,0)/p50.length).toFixed(1)+" m/s",""],["Average test error",e[0],e[1]]];
 document.getElementById("cards").innerHTML=c.map(x=>`<div class="card"><span>${x[0]}</span><b>${x[1]}</b>${x[2]?"<small>"+x[2]+"</small>":""}</div>`).join("");
}
function draw(){
 const k=cur,n=DATA.length,u=CFG[k].unit;
 const hi=Math.max(...DATA.map(r=>r[k+"_p90"]),0.1),sc=niceMax(hi*1.05);
 const X=i=>ML+i*(W-ML-MR)/(n-1),Y=v=>MT+(1-v/sc.max)*(H-MT-MB);
 let s=`<svg viewBox="0 0 ${W} ${H}" id="svg">`;
 for(let v=0;v<=sc.max+1e-9;v+=sc.step)s+=`<line x1="${ML}" x2="${W-MR}" y1="${Y(v)}" y2="${Y(v)}" stroke="#e6ecec"/><text x="${ML-8}" y="${Y(v)+4}" text-anchor="end" font-size="13" fill="#555">${+v.toFixed(2)}</text>`;
 s+=`<text transform="translate(14 ${(H-MB)/2}) rotate(-90)" text-anchor="middle" font-size="13" fill="#555">${u}</text>`;
 const every=Math.max(1,Math.round(2/STEP_H));
 DATA.forEach((r,i)=>{if(i%every===0)s+=`<text transform="translate(${X(i)+4} ${H-MB+14}) rotate(45)" font-size="12" fill="#555">${r.t}</text>`;});
 const up=DATA.map((r,i)=>X(i)+","+Y(r[k+"_p90"])),lo=DATA.map((r,i)=>X(i)+","+Y(r[k+"_p10"])).reverse();
 s+=`<polygon points="${up.concat(lo).join(" ")}" fill="#cfdcdf" opacity="0.8"/>`;
 s+=`<polyline points="${DATA.map((r,i)=>X(i)+","+Y(r[k+"_p50"])).join(" ")}" fill="none" stroke="${col}" stroke-width="3"/>`;
 const now=Date.now(),t0=DATA[0].ts,t1=DATA[n-1].ts;
 if(now>=t0&&now<=t1){const nx=ML+(now-t0)/(t1-t0)*(W-ML-MR);s+=`<line x1="${nx}" x2="${nx}" y1="${MT}" y2="${H-MB}" stroke="#c0392b" stroke-width="2"/>`;}
 s+=`<line id="vl" y1="${MT}" y2="${H-MB}" stroke="#889" stroke-dasharray="4" style="display:none"/><circle id="hc" r="7" fill="${col}" stroke="#fff" stroke-width="2" style="display:none"/></svg>`;
 const ch=document.getElementById("chart"),tip=document.getElementById("tip");
 ch.querySelectorAll("svg").forEach(e=>e.remove());ch.insertAdjacentHTML("afterbegin",s);
 const svg=document.getElementById("svg");
 svg.onmousemove=e=>{const b=svg.getBoundingClientRect(),x=(e.clientX-b.left)*W/b.width;
  const i=Math.max(0,Math.min(n-1,Math.round((x-ML)*(n-1)/(W-ML-MR)))),r=DATA[i];
  const vl=document.getElementById("vl"),hc=document.getElementById("hc");
  vl.setAttribute("x1",X(i));vl.setAttribute("x2",X(i));vl.style.display="";
  hc.setAttribute("cx",X(i));hc.setAttribute("cy",Y(r[k+"_p50"]));hc.style.display="";
  tip.innerHTML=`<b>${r.t}</b><br>P10: ${r[k+"_p10"]}<br>P90: ${r[k+"_p90"]}<br>Expected (P50): ${r[k+"_p50"]} ${u}`;
  tip.style.display="block";tip.style.left=Math.min(X(i)*b.width/W+14,b.width-190)+"px";tip.style.top="30px";};
 svg.onmouseleave=()=>{tip.style.display="none";document.getElementById("vl").style.display="none";document.getElementById("hc").style.display="none";};
 cards();
}
function pick(k){cur=k;t_ghi.className=k==="ghi"?"on":"";t_wind.className=k==="wind"?"on":"";draw();}
t_ghi.onclick=()=>pick("ghi");t_wind.onclick=()=>pick("wind");
range.textContent=DATA[0].t+" to "+DATA[DATA.length-1].t;
(function banners(){
 const show=(id,msg)=>{const e=document.getElementById(id);e.textContent=msg;e.style.display="block";};
 const hrs=(Date.now()-DATA[0].ts)/3.6e6;
 if(META.source&&META.source.startsWith("FALLBACK"))show("b_src","Not a real forecast: the weather download failed, so these are past averages.");
 if(Date.now()>DATA[DATA.length-1].ts)show("b_old","This forecast has expired. The newest run has not been published yet.");
 else if(hrs>6)show("b_age","This forecast was issued "+Math.round(hrs)+" hours ago. The page refreshes every 3 hours, so a run may have failed.");
})();
draw();
</script></body></html>"""


def main():
    d = pd.read_csv("live_forecast.csv", index_col=0, parse_dates=True)
    meta = json.load(open("live_meta.json")) if os.path.exists("live_meta.json") else {}
    rows = []
    for t, r in d.iterrows():
        row = {"t": t.strftime("%a %H:%M"),
               "ts": int(t.tz_localize("Asia/Kolkata").timestamp() * 1000)}
        row.update({c: round(float(r[c]), 1) for c in d.columns})
        rows.append(row)
    step_h = (d.index[1] - d.index[0]) / timedelta(hours=1)
    issued = meta.get("issued_at_IST") or datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%d %b %Y %H:%M")
    built = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%d %b %Y %H:%M")
    table = d.rename_axis(None).to_html(border=0)
    html = (TEMPLATE
            .replace("__DATA__", json.dumps(rows)).replace("__ERR__", json.dumps(TEST_ERROR))
            .replace("__STEPH__", str(step_h)).replace("__META__", json.dumps(meta))
            .replace("__BUILT__", json.dumps(built)).replace("__ISSUED__", issued)
            .replace("__TABLE__", table))
    page = Path("dashboard.html").resolve()
    page.write_text(html, encoding="utf-8")
    print("Saved", page)
    if not os.environ.get("CI"):
        webbrowser.open(page.as_uri())


if __name__ == "__main__":
    main()
