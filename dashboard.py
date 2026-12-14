"""Build dashboard.html (interactive) from live_forecast.csv and open it.

Run after live_forecast.py:  python dashboard.py
Needs: pandas, matplotlib. The page itself needs no internet.
"""
import base64
import io
import json
import webbrowser
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# From your 273-day battery simulation (example system). Update if you rerun it.
SAVINGS = {"Basic\nbattery": 43472, "Night\ntimer": 139073, "P10\nforecast": 142249,
           "P50\nforecast": 160121, "Perfect\n(reference)": 174250}
# From your accuracy tests: average error of our model vs uncorrected ECMWF
TEST_ERROR = {"ghi": ("56 W/m²", "ECMWF alone: 63"), "wind": ("1.22 m/s", "ECMWF alone: 1.38")}


def savings_picture():
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bars = ax.bar(list(SAVINGS), list(SAVINGS.values()),
                  color=["#999", "#999", "#4682b4", "#4682b4", "#ccc"])
    ax.bar_label(bars, labels=[f"{v:,}" for v in SAVINGS.values()])
    ax.set_ylabel("Rupees saved vs no battery")
    ax.margins(y=0.12)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return f'<img style="width:100%" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GridFlex weather forecast</title>
<style>
*{box-sizing:border-box}
body{font-family:Segoe UI,Arial,sans-serif;background:#f6f8f8;margin:0;padding:28px;color:#16302f;max-width:1400px;margin:auto}
h1{font-size:40px;margin:0 0 6px} .sub{color:#4a5d5c;margin:0 0 20px;font-size:17px}
.tabs{display:flex;gap:10px;margin-bottom:18px}
.tabs button{font:inherit;font-size:17px;padding:10px 26px;border:1px solid #0b5563;border-radius:8px;background:#fff;color:#0b5563;cursor:pointer}
.tabs button.on{background:#0b5563;color:#fff}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px;margin-bottom:18px}
.card,.panel{background:#fff;border:1px solid #dfe7e7;border-radius:10px;padding:18px}
.card span{display:block;font-size:18px;margin-bottom:6px} .card b{font-size:32px} .card small{display:block;color:#667;margin-top:4px}
.panel{margin-bottom:18px} .panel h3{margin:0 0 10px}
#chart{position:relative}
svg{width:100%;height:auto;display:block}
#tip{position:absolute;pointer-events:none;background:#222;color:#fff;border-radius:6px;padding:8px 10px;font-size:14px;line-height:1.5;display:none;white-space:nowrap}
.legend{display:flex;gap:20px;justify-content:center;font-size:14px;margin-bottom:6px}
.legend i{display:inline-block;width:34px;height:12px;vertical-align:middle;margin-right:6px}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:18px}
table{width:100%;border-collapse:collapse;text-align:right} td,th{padding:4px 8px;border-bottom:1px solid #eef}
.note{color:#667;font-size:14px}
</style></head><body>
<h1>GridFlex day-ahead weather forecast</h1>
<p class="sub">Next 24 hours: <b id="range"></b>. Last updated __UPDATED__. ECMWF forecast corrected for the site.</p>
<div class="tabs"><button id="t_ghi" class="on">Sunlight</button><button id="t_wind">Wind</button></div>
<div class="cards" id="cards"></div>
<div class="panel">
 <div class="legend"><span><i style="background:#cfdcdf"></i>P10 to P90 range</span><span><i style="background:#0b5563"></i>Expected (P50)</span></div>
 <div id="chart"><div id="tip"></div></div>
</div>
<div class="two">
 <div class="panel"><h3>Battery savings (simulated, 273 past days)</h3>__SAVINGS__
  <p class="note">Example battery, load and tariffs. Not real site values.</p></div>
 <div class="panel"><h3>How accurate was it in past tests?</h3>
  <table><tr><th></th><th>Our model</th><th>ECMWF alone</th></tr>
  <tr><td>Sunlight, daylight hours</td><td>56 W/m²</td><td>63 W/m²</td></tr>
  <tr><td>Wind speed</td><td>1.22 m/s</td><td>1.38 m/s</td></tr></table>
  <p class="note">Tested against NASA estimates, not sensors at the site. Lower is better.</p></div>
</div>
<div class="panel"><details><summary>Hourly values</summary>__TABLE__</details></div>
<script>
const DATA = __DATA__;
const CFG = {
 ghi:{unit:"W/m²",color:"#0b5563",label:"Sunlight"},
 wind:{unit:"m/s",color:"#0b5563",label:"Wind"}};
let cur = "ghi";
const W=1000,H=430,ML=60,MR=20,MT=15,MB=70;
function niceMax(v){const s=[1,2,5,10];let p=Math.pow(10,Math.floor(Math.log10(v/4)));
 for(const m of s){if(v/(m*p)<=5)return {max:Math.ceil(v/(m*p))*m*p,step:m*p};}return {max:v,step:v/5};}
function fmt(v){return v>=100?v.toFixed(0):v.toFixed(1);}
function cards(rows){
 const k=cur, p50=rows.map(r=>r[k+"_p50"]);
 const mx=Math.max(...p50), at=rows[p50.indexOf(mx)].t;
 const err=__ERR__[k];
 const c = k==="ghi" ?
  [["Peak sunlight",fmt(mx)+" W/m²",""],["Peak time",at,""],
   ["Sunlight energy in 24 hours",(p50.reduce((a,b)=>a+b,0)/1000).toFixed(1)+" kWh/m²",""],
   ["Average test error",err[0],err[1]]] :
  [["Highest wind",fmt(mx)+" m/s",""],["Time of highest wind",at,""],
   ["Average wind",(p50.reduce((a,b)=>a+b,0)/p50.length).toFixed(1)+" m/s",""],
   ["Average test error",err[0],err[1]]];
 document.getElementById("cards").innerHTML=c.map(x=>`<div class="card"><span>${x[0]}</span><b>${x[1]}</b>${x[2]?"<small>"+x[2]+"</small>":""}</div>`).join("");
}
function draw(){
 const k=cur, n=DATA.length, u=CFG[k].unit, col=CFG[k].color;
 const hi=Math.max(...DATA.map(r=>r[k+"_p90"]),0.1), sc=niceMax(hi*1.05);
 const X=i=>ML+i*(W-ML-MR)/(n-1), Y=v=>MT+(1-v/sc.max)*(H-MT-MB);
 let s=`<svg viewBox="0 0 ${W} ${H}" id="svg">`;
 for(let v=0;v<=sc.max+1e-9;v+=sc.step){s+=`<line x1="${ML}" x2="${W-MR}" y1="${Y(v)}" y2="${Y(v)}" stroke="#e6ecec"/><text x="${ML-8}" y="${Y(v)+4}" text-anchor="end" font-size="13" fill="#555">${+v.toFixed(2)}</text>`;}
 s+=`<text transform="translate(14 ${(H-MB)/2}) rotate(-90)" text-anchor="middle" font-size="13" fill="#555">${u}</text>`;
 DATA.forEach((r,i)=>{if(i%2===0)s+=`<text transform="translate(${X(i)+4} ${H-MB+14}) rotate(45)" font-size="12" fill="#555">${r.t}</text>`;});
 const up=DATA.map((r,i)=>X(i)+","+Y(r[k+"_p90"])), lo=DATA.map((r,i)=>X(i)+","+Y(r[k+"_p10"])).reverse();
 s+=`<polygon points="${up.concat(lo).join(" ")}" fill="#cfdcdf" opacity="0.8"/>`;
 s+=`<polyline points="${DATA.map((r,i)=>X(i)+","+Y(r[k+"_p50"])).join(" ")}" fill="none" stroke="${col}" stroke-width="3"/>`;
 DATA.forEach((r,i)=>{s+=`<circle cx="${X(i)}" cy="${Y(r[k+"_p50"])}" r="3.5" fill="${col}"/>`;});
 s+=`<line id="vl" y1="${MT}" y2="${H-MB}" stroke="#889" stroke-dasharray="4" style="display:none"/>`;
 s+=`<circle id="hc" r="7" fill="${col}" stroke="#fff" stroke-width="2" style="display:none"/></svg>`;
 const ch=document.getElementById("chart"), tip=document.getElementById("tip");
 ch.querySelectorAll("svg").forEach(e=>e.remove()); ch.insertAdjacentHTML("afterbegin",s);
 const svg=document.getElementById("svg");
 svg.onmousemove=e=>{const b=svg.getBoundingClientRect(), x=(e.clientX-b.left)*W/b.width;
  const i=Math.max(0,Math.min(n-1,Math.round((x-ML)*(n-1)/(W-ML-MR)))), r=DATA[i];
  const vl=document.getElementById("vl"), hc=document.getElementById("hc");
  vl.setAttribute("x1",X(i));vl.setAttribute("x2",X(i));vl.style.display="";
  hc.setAttribute("cx",X(i));hc.setAttribute("cy",Y(r[k+"_p50"]));hc.style.display="";
  tip.innerHTML=`<b>${r.t}</b><br>P10: ${r[k+"_p10"]}<br>P90: ${r[k+"_p90"]}<br>Expected (P50): ${r[k+"_p50"]} ${u}`;
  tip.style.display="block";
  const px=X(i)*b.width/W; tip.style.left=Math.min(px+14,b.width-170)+"px"; tip.style.top="30px";};
 svg.onmouseleave=()=>{tip.style.display="none";document.getElementById("vl").style.display="none";document.getElementById("hc").style.display="none";};
 cards(DATA);
}
function pick(k){cur=k;document.getElementById("t_ghi").className=k==="ghi"?"on":"";document.getElementById("t_wind").className=k==="wind"?"on":"";draw();}
document.getElementById("t_ghi").onclick=()=>pick("ghi");
document.getElementById("t_wind").onclick=()=>pick("wind");
document.getElementById("range").textContent=DATA[0].t+" to "+DATA[DATA.length-1].t;
draw();
</script></body></html>"""


def main():
    d = pd.read_csv("live_forecast.csv", index_col=0, parse_dates=True)
    rows = []
    for t, r in d.iterrows():
        row = {"t": t.strftime("%a %H:%M")}
        row.update({c: round(float(r[c]), 1) for c in d.columns})
        rows.append(row)
    ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    html = (TEMPLATE
            .replace("__DATA__", json.dumps(rows))
            .replace("__ERR__", json.dumps(TEST_ERROR))
            .replace("__UPDATED__", ist.strftime("%d %b %Y, %H:%M IST"))
            .replace("__SAVINGS__", savings_picture())
            .replace("__TABLE__", d.rename_axis(None).to_html(border=0)))
    page = Path("dashboard.html").resolve()
    page.write_text(html, encoding="utf-8")
    print("Saved", page)
    webbrowser.open(page.as_uri())


if __name__ == "__main__":
    main()