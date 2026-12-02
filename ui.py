"""Visual layer: CSS theme, animated hero, gauge, bars, and Streamlit-version compatibility helpers."""
from __future__ import annotations

import html as _h
import json

import streamlit as st

VIOLET, CYAN, RED, GREEN, AMBER = "#7c5cff", "#22d3ee", "#ff5d7a", "#2ee59d", "#ffb84d"

CSS = """
<style>
.stApp{background:radial-gradient(1100px 560px at 8% -8%,rgba(124,92,255,.20),transparent 60%),
radial-gradient(900px 480px at 100% 0%,rgba(34,211,238,.13),transparent 55%),#0b0d14;}
[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer{visibility:hidden;}
.block-container{padding-top:1rem;max-width:1180px;}
h1,h2,h3{letter-spacing:.2px}
.card{background:linear-gradient(180deg,rgba(255,255,255,.06),rgba(255,255,255,.02));
border:1px solid rgba(255,255,255,.09);border-radius:18px;padding:18px 22px;margin:10px 0;animation:fadeUp .55s ease both}
.card h4{margin:0 0 10px 0;font-weight:700}
.muted{color:#9aa1bd;font-size:.9rem}
.pill{display:inline-block;padding:3px 11px;border-radius:999px;font-size:.78rem;border:1px solid rgba(255,255,255,.16);
margin:3px 6px 3px 0;color:#cfd4ea;background:rgba(255,255,255,.04)}
.pill.warn{border-color:rgba(255,184,77,.5);color:#ffcf85}
.grad{background:linear-gradient(90deg,#7c5cff,#22d3ee);-webkit-background-clip:text;background-clip:text;color:transparent}
.verdict{font-size:2.1rem;font-weight:800;line-height:1.1;margin:2px 0 6px 0}
.tabs-note{color:#9aa1bd}
.stTabs [data-baseweb="tab-list"]{gap:4px;border-bottom:1px solid rgba(255,255,255,.08)}
.stTabs [data-baseweb="tab"]{border-radius:10px 10px 0 0;padding:9px 16px;font-weight:600}
.stTabs [aria-selected="true"]{background:rgba(124,92,255,.16)}
.stButton>button,.stDownloadButton>button{border-radius:12px;border:1px solid rgba(255,255,255,.15);transition:all .18s ease}
.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-1px);border-color:#7c5cff;box-shadow:0 8px 22px rgba(124,92,255,.28)}
.stButton>button[kind="primary"],button[data-testid="stBaseButton-primary"]{background:linear-gradient(90deg,#7c5cff,#22d3ee);border:0;color:#fff;font-weight:700}
textarea,input{border-radius:14px !important}
[data-testid="stMetric"]{background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);border-radius:14px;padding:12px 16px}
.row{display:flex;align-items:center;gap:10px;margin:7px 0}
.row .lbl{width:150px;font-size:.88rem;color:#cfd4ea;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.row .track{flex:1;height:10px;border-radius:6px;background:rgba(255,255,255,.07);overflow:hidden}
.row .fill{height:100%;border-radius:6px;animation:grow .9s ease both;transform-origin:left}
.row .val{width:64px;text-align:right;font-size:.82rem;color:#9aa1bd}
.strip{display:flex;height:34px;border-radius:10px;overflow:hidden;border:1px solid rgba(255,255,255,.1);margin:8px 0}
.strip div{height:100%;transition:filter .2s}
.strip div:hover{filter:brightness(1.4)}
.sent{padding:7px 10px;border-radius:9px;margin:5px 0;font-size:.93rem;line-height:1.5;border-left:4px solid}
.xray{line-height:1.9;font-size:1.02rem}
.step{display:flex;gap:14px;align-items:flex-start;margin:12px 0}
.step .n{min-width:38px;height:38px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:800;
background:linear-gradient(135deg,#7c5cff,#22d3ee);color:#fff;animation:pulse 3s ease-in-out infinite}
.cm{display:grid;grid-template-columns:auto 1fr 1fr;gap:6px;align-items:stretch;max-width:520px}
.cm div{padding:14px 10px;border-radius:12px;text-align:center}
.foot{text-align:center;color:#7b829f;font-size:.85rem;margin:34px 0 10px 0}
@keyframes fadeUp{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(124,92,255,.5)}50%{box-shadow:0 0 0 9px rgba(124,92,255,0)}}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- compatibility helpers
def html_frame(markup: str, height: int) -> None:
    """Render a self-contained HTML/JS snippet (st.iframe on new Streamlit, components.html on older)."""
    if hasattr(st, "iframe"):
        try:
            st.iframe(markup, height=height)
            return
        except Exception:
            pass
    import streamlit.components.v1 as components
    components.html(markup, height=height)


def table(df, **kw) -> None:
    try:
        st.dataframe(df, hide_index=True, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, hide_index=True, use_container_width=True, **kw)


def button(label: str, **kw):
    try:
        return st.button(label, width="stretch", **kw)
    except TypeError:
        return st.button(label, use_container_width=True, **kw)


def card(title: str, body_html: str) -> None:
    st.markdown(f'<div class="card"><h4>{title}</h4>{body_html}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- animated hero
_HERO = """<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;height:100%;background:transparent;font-family:'Segoe UI',system-ui,Arial,sans-serif;overflow:hidden}
.wrap{position:relative;height:100%;border-radius:22px;overflow:hidden;border:1px solid rgba(255,255,255,.09);
background:linear-gradient(135deg,rgba(124,92,255,.14),rgba(34,211,238,.07) 60%,rgba(11,13,20,.2))}
canvas{position:absolute;inset:0;width:100%;height:100%}
.txt{position:relative;z-index:2;padding:30px 34px}
.k{color:#22d3ee;letter-spacing:3px;font-size:12px;font-weight:700;text-transform:uppercase}
h1{margin:6px 0 4px 0;font-size:46px;line-height:1.05;color:#fff;font-weight:800}
h1 span{background:linear-gradient(90deg,#7c5cff,#22d3ee);-webkit-background-clip:text;background-clip:text;color:transparent}
p{margin:6px 0 0 0;color:#b9bfd8;font-size:16px;min-height:24px}
.cur{display:inline-block;width:2px;height:1em;background:#22d3ee;margin-left:3px;animation:b 1s steps(1) infinite;vertical-align:-2px}
@keyframes b{50%{opacity:0}}
.chips{margin-top:14px}.chips i{font-style:normal;display:inline-block;margin:0 8px 6px 0;padding:4px 12px;border-radius:99px;
font-size:12px;color:#d6dbf2;border:1px solid rgba(255,255,255,.18);background:rgba(255,255,255,.05)}
@media(max-width:640px){h1{font-size:30px}}
</style></head><body><div class="wrap"><canvas id="c"></canvas><div class="txt">
<div class="k">Explainable NLP</div><h1>Fake News <span>Classifier</span></h1>
<p id="t"></p><div class="chips"><i>TF-IDF</i><i>scikit-learn</i><i>Word-level explanations</i><i>Leakage-aware</i></div></div></div>
<script>
const cv=document.getElementById('c'),x=cv.getContext('2d');let W,H,N=[];const DPR=window.devicePixelRatio||1;
function size(){W=cv.clientWidth;H=cv.clientHeight;cv.width=W*DPR;cv.height=H*DPR;x.setTransform(DPR,0,0,DPR,0,0)}
size();addEventListener('resize',size);
for(let i=0;i<46;i++)N.push({x:Math.random()*W,y:Math.random()*H,vx:(Math.random()-.5)*.35,vy:(Math.random()-.5)*.35,r:1.6+Math.random()*2.2});
let pulses=[];
function frame(){x.clearRect(0,0,W,H);
for(const n of N){n.x+=n.vx;n.y+=n.vy;if(n.x<0||n.x>W)n.vx*=-1;if(n.y<0||n.y>H)n.vy*=-1}
for(let i=0;i<N.length;i++)for(let j=i+1;j<N.length;j++){const a=N[i],b=N[j],d=Math.hypot(a.x-b.x,a.y-b.y);
if(d<130){x.strokeStyle='rgba(124,92,255,'+(0.28*(1-d/130))+')';x.lineWidth=1;x.beginPath();x.moveTo(a.x,a.y);x.lineTo(b.x,b.y);x.stroke();
if(Math.random()<.0009)pulses.push({a:a,b:b,t:0})}}
for(const n of N){x.fillStyle='rgba(34,211,238,.75)';x.beginPath();x.arc(n.x,n.y,n.r,0,7);x.fill()}
pulses=pulses.filter(p=>p.t<1);for(const p of pulses){p.t+=.02;const px=p.a.x+(p.b.x-p.a.x)*p.t,py=p.a.y+(p.b.y-p.a.y)*p.t;
x.fillStyle='rgba(255,255,255,.95)';x.beginPath();x.arc(px,py,3,0,7);x.fill()}
requestAnimationFrame(frame)}frame();
const lines=__LINES__;let li=0,ci=0,del=false;const el=document.getElementById('t');
function type(){const s=lines[li];el.innerHTML=s.slice(0,ci)+'<span class="cur"></span>';
if(!del&&ci<s.length){ci++;setTimeout(type,34)}else if(!del){del=true;setTimeout(type,1500)}
else if(ci>0){ci--;setTimeout(type,16)}else{del=false;li=(li+1)%lines.length;setTimeout(type,300)}}type();
</script></body></html>"""


def hero(lines: list[str], height: int = 230) -> None:
    html_frame(_HERO.replace("__LINES__", json.dumps(lines)), height)


# --------------------------------------------------------------------------- gauge
_GAUGE = """<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;background:transparent;font-family:'Segoe UI',system-ui,Arial,sans-serif;color:#fff;text-align:center}
.w{padding-top:6px}svg{width:100%;max-width:330px}
.big{font-size:40px;font-weight:800}.lab{font-size:15px;color:#b9bfd8;margin-top:-6px}
.sub{font-size:12px;color:#8e95b3;margin-top:4px}
</style></head><body><div class="w">
<svg viewBox="0 0 240 150"><defs><linearGradient id="g" x1="0" x2="1"><stop offset="0" stop-color="#2ee59d"/><stop offset=".5" stop-color="#ffb84d"/><stop offset="1" stop-color="#ff5d7a"/></linearGradient></defs>
<path d="M 20 125 A 100 100 0 0 1 220 125" fill="none" stroke="rgba(255,255,255,.09)" stroke-width="16" stroke-linecap="round"/>
<path id="arc" d="M 20 125 A 100 100 0 0 1 220 125" fill="none" stroke="url(#g)" stroke-width="16" stroke-linecap="round" stroke-dasharray="314.16" stroke-dashoffset="314.16"/>
<g id="needle" transform="rotate(-90 120 125)"><line x1="120" y1="125" x2="120" y2="42" stroke="#fff" stroke-width="3" stroke-linecap="round"/><circle cx="120" cy="125" r="7" fill="#fff"/></g>
<text x="20" y="147" fill="#2ee59d" font-size="10">REAL-STYLE</text><text x="220" y="147" fill="#ff5d7a" font-size="10" text-anchor="end">FAKE-STYLE</text></svg>
<div class="big" id="pct">0%</div><div class="lab">__LABEL__</div><div class="sub">__SUB__</div></div>
<script>
const P=__P__,arc=document.getElementById('arc'),nd=document.getElementById('needle'),pc=document.getElementById('pct');
let t0=null;function run(ts){if(!t0)t0=ts;let k=Math.min((ts-t0)/1300,1);k=1-Math.pow(1-k,3);const v=P*k;
arc.setAttribute('stroke-dashoffset',314.16*(1-v));nd.setAttribute('transform','rotate('+(-90+180*v)+' 120 125)');
pc.textContent=Math.round(v*100)+'%';if(k<1)requestAnimationFrame(run)}requestAnimationFrame(run);
</script></body></html>"""


def gauge(prob_fake: float, label: str, sub: str = "fake-style score", height: int = 235) -> None:
    html_frame(_GAUGE.replace("__P__", f"{prob_fake:.4f}").replace("__LABEL__", _h.escape(label))
               .replace("__SUB__", _h.escape(sub)), height)


# --------------------------------------------------------------------------- html fragments
def bars_html(items, color: str, fmt: str = "{:+.3f}", absolute: bool = True) -> str:
    items = list(items)
    if not items:
        return '<div class="muted">Nothing to show.</div>'
    big = max(abs(v) for _, v in items) or 1.0
    rows = []
    for i, (label, v) in enumerate(items):
        w = max(4, int(100 * abs(v) / big))
        rows.append(f'<div class="row"><div class="lbl" title="{_h.escape(label)}">{_h.escape(label)}</div>'
                    f'<div class="track"><div class="fill" style="width:{w}%;background:{color};animation-delay:{i * 0.06:.2f}s"></div></div>'
                    f'<div class="val">{fmt.format(v)}</div></div>')
    return "".join(rows)


def meter_html(label: str, value_text: str, pct: float, color: str = VIOLET) -> str:
    pct = max(0, min(100, pct))
    return (f'<div class="row"><div class="lbl">{_h.escape(label)}</div><div class="track">'
            f'<div class="fill" style="width:{pct:.0f}%;background:{color}"></div></div>'
            f'<div class="val">{_h.escape(value_text)}</div></div>')


def _tint(p: float) -> str:
    a = 0.12 + 0.55 * min(1.0, abs(p - 0.5) * 2)
    return f"rgba(255,93,122,{a:.2f})" if p >= 0.5 else f"rgba(46,229,157,{a:.2f})"


def sentence_strip_html(scored) -> str:
    if not scored:
        return ""
    total = sum(max(len(s), 1) for s, _ in scored)
    segs = "".join(f'<div title="{p:.0%} fake-style: {_h.escape(s[:90])}" style="width:{100 * max(len(s), 1) / total:.2f}%;background:{_tint(p)}"></div>'
                   for s, p in scored)
    return f'<div class="strip">{segs}</div>'


def sentence_list_html(scored) -> str:
    out = []
    for s, p in scored:
        col = RED if p >= 0.5 else GREEN
        out.append(f'<div class="sent" style="background:{_tint(p)};border-left-color:{col}">{_h.escape(s)}'
                   f'<span class="muted"> &nbsp;{p:.0%}</span></div>')
    return "".join(out)


def confusion_html(cm) -> str:
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    big = max(tn, fp, fn, tp) or 1
    cell = lambda v, good: (f'<div style="background:rgba({"46,229,157" if good else "255,93,122"},{0.15 + 0.6 * v / big:.2f});'
                            f'font-size:1.4rem;font-weight:800">{v:,}</div>')
    return ('<div class="cm"><div></div><div class="muted">Predicted real</div><div class="muted">Predicted fake</div>'
            f'<div class="muted">Actually real</div>{cell(tn, True)}{cell(fp, False)}'
            f'<div class="muted">Actually fake</div>{cell(fn, False)}{cell(tp, True)}</div>')


def steps_html(steps) -> str:
    return "".join(f'<div class="step"><div class="n">{i}</div><div><b>{_h.escape(t)}</b><br>'
                   f'<span class="muted">{_h.escape(d)}</span></div></div>' for i, (t, d) in enumerate(steps, 1))
