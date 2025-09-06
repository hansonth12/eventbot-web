# app.py
import asyncio, json, ssl
from collections import deque, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import websockets
import certifi
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

APP_TITLE = "EventBot One-Box"
print(f"{APP_TITLE} starting…")

app = FastAPI(title=APP_TITLE, version="1.0")

# ----------------- Binance stream + state -----------------
SYMBOL = "btcusdt"  # Binance USDT-m perpetual (lowercase for streams)
STREAM_URL = (
    f"wss://fstream.binance.com/stream?streams="
    f"{SYMBOL}@depth20@100ms/"
    f"{SYMBOL}@kline_1m/"
    f"{SYMBOL}@forceOrder/"
    f"{SYMBOL}@trade"
)
SSL_CTX = ssl.create_default_context(cafile=certifi.where())

best_bid = None
best_ask = None
bids: List = []                   # [(price, qty)] desc
asks: List = []                   # [(price, qty)] asc
k_close = deque(maxlen=180)       # ~3 hours of 1m closes
liq_events = deque()              # (ts, price, qty, side)

def now_utc(): return datetime.now(timezone.utc)
def ema(series, span): return float(pd.Series(series, dtype=float).ewm(span=span, adjust=False).mean().iloc[-1])

def realized_vol_bps(prices, window=15):
    if len(prices) < window + 1: return None
    arr = np.array(prices[-(window+1):], dtype=float)
    rets = np.diff(np.log(arr))
    sigma = np.std(rets) * np.sqrt(60.0 / window)
    return float(sigma * 10_000)

def bps_dist(price_ref, price_level): return abs((price_level - price_ref) / price_ref) * 10_000

@dataclass
class LiqMetrics:
    above_dist_bps: float; above_size_norm: float; below_dist_bps: float; below_size_norm: float

@dataclass
class OBMetrics:
    wall_ratio: float; largest_wall_side: str; largest_wall_dist_bps: float

@dataclass
class MomoVol:
    trend_sign: int; rv_percentile: float; is_chop: bool

@dataclass
class Decision:
    side: str; confidence: int; reasons: list  # "YES", "NO", "NO-TRADE"

def compute_ob_metrics() -> OBMetrics:
    global bids, asks, best_bid, best_ask
    if not bids or not asks or best_bid is None or best_ask is None:
        return OBMetrics(1.0, "above", 9999.0)
    mid = (best_bid + best_ask) / 2.0
    band_bps = 25
    asks_in = sum(q for p, q in asks if bps_dist(mid, p) <= band_bps)
    bids_in = sum(q for p, q in bids if bps_dist(mid, p) <= band_bps)
    wall_ratio = (asks_in / bids_in) if bids_in > 0 else 1.0
    largest_qty, largest_side, largest_dist = 0.0, "above", 9999.0
    for p, q in asks:
        d = bps_dist(mid, p)
        if d <= band_bps and q > largest_qty: largest_qty, largest_side, largest_dist = q, "above", d
    for p, q in bids:
        d = bps_dist(mid, p)
        if d <= band_bps and q > largest_qty: largest_qty, largest_side, largest_dist = q, "below", d
    return OBMetrics(float(wall_ratio), largest_side, float(largest_dist))

def compute_liq_metrics(price_now: float) -> LiqMetrics:
    cutoff = now_utc() - timedelta(minutes=60)
    while liq_events and liq_events[0][0] < cutoff: liq_events.popleft()
    if not liq_events: return LiqMetrics(50.0, 0.0, 50.0, 0.0)
    window_bps, bin_size_bps = 75, 5
    buckets_above, buckets_below = defaultdict(float), defaultdict(float)
    for ts, px, qty, side in liq_events:
        d = ((px - price_now) / price_now) * 10_000
        if abs(d) <= window_bps:
            key = int(abs(d) // bin_size_bps) * bin_size_bps
            (buckets_above if d >= 0 else buckets_below)[key] += qty
    def nearest_and_norm(b):
        if not b: return 50.0, 0.0
        nearest, mx = min(b.keys()), max(b.values())
        return float(nearest), (b.get(nearest, 0.0) / mx if mx > 0 else 0.0)
    a_dist, a_norm = nearest_and_norm(buckets_above)
    b_dist, b_norm = nearest_and_norm(buckets_below)
    return LiqMetrics(a_dist, a_norm, b_dist, b_norm)

def compute_momo_vol() -> MomoVol:
    if len(k_close) < 10: return MomoVol(0, 50.0, True)
    ema_fast, ema_slow = ema(k_close, 3), ema(k_close, 9)
    trend = +1 if ema_fast > ema_slow * 1.0002 else (-1 if ema_fast < ema_slow * 0.9998 else 0)
    rv15, rv60 = realized_vol_bps(list(k_close), 15), realized_vol_bps(list(k_close), 60)
    if rv15 is None or rv60 is None or rv60 == 0: rv_pct = 50.0
    else: rv_pct = float(min(100.0, max(0.0, ((rv15 / (rv60 + 1e-9)) - 0.5) * 200)))
    is_chop = (abs(ema_fast - ema_slow) / max(1e-9, ema_slow)) < 0.0005 or (rv15 is not None and rv15 < 3)
    return MomoVol(trend, rv_pct, is_chop)

def decide_bet(strike: float, price_now: float) -> Decision:
    liq, ob, mv = compute_liq_metrics(price_now), compute_ob_metrics(), compute_momo_vol()
    if mv.is_chop: return Decision("NO-TRADE", 25, ["chop regime"])
    if mv.rv_percentile > 95: return Decision("NO-TRADE", 20, [f"rv too hot ({mv.rv_percentile:.0f}p)"])
    above_needed = strike >= price_now
    # liquidation geometry
    if above_needed and (liq.above_dist_bps <= 15 and mv.trend_sign < 0): return Decision("NO", 55, ["nearby liq above + downtrend"])
    if (not above_needed) and (liq.below_dist_bps <= 15 and mv.trend_sign > 0): return Decision("YES", 55, ["nearby liq below + uptrend"])
    # walls
    if above_needed and ob.largest_wall_side == "above" and ob.largest_wall_dist_bps <= 10 and ob.wall_ratio > 1.6:
        return Decision("NO", 60, ["ask wall blocking"])
    if (not above_needed) and ob.largest_wall_side == "below" and ob.largest_wall_dist_bps <= 10 and ob.wall_ratio < 0.62:
        return Decision("YES", 60, ["bid wall blocking"])
    # trend
    if above_needed and mv.trend_sign > 0: return Decision("YES", 70, ["trend up"])
    if (not above_needed) and mv.trend_sign < 0: return Decision("NO", 70, ["trend down"])
    # too close
    dist_to_strike_bps = abs((price_now - strike) / price_now) * 10_000
    if dist_to_strike_bps <= 6: return Decision("NO-TRADE", 35, ["too close to strike"])
    return Decision("NO-TRADE", 40, ["no clear edge"])

def decide_between(low: float, high: float, price_now: float):
    d_low, d_high = decide_bet(low, price_now), decide_bet(high, price_now)  # want YES and NO respectively
    ok_low, ok_high = (d_low.side == "YES"), (d_high.side == "NO")
    if d_low.side == "NO-TRADE" or d_high.side == "NO-TRADE":
        conf = min(d_low.confidence if d_low.side != "NO-TRADE" else 35,
                   d_high.confidence if d_high.side != "NO-TRADE" else 35)
        reasons = []
        if d_low.side == "NO-TRADE": reasons += [f"low: {', '.join(d_low.reasons)}"]
        if d_high.side == "NO-TRADE": reasons += [f"high: {', '.join(d_high.reasons)}"]
        return "DON'T BUY", conf, reasons, d_low, d_high
    if ok_low and ok_high:
        conf = int((d_low.confidence + d_high.confidence) / 2)
        reasons = [f"above low: {', '.join(d_low.reasons)}", f"below high: {', '.join(d_high.reasons)}"]
        return "BUY", min(conf, 90), reasons, d_low, d_high
    reasons = []
    if not ok_low: reasons += [f"engine not favoring above low ({d_low.side})"]
    if not ok_high: reasons += [f"engine not favoring below high ({d_high.side})"]
    conf = int((d_low.confidence + d_high.confidence) / 2)
    return "DON'T BUY", conf, reasons, d_low, d_high

def verdict_lines(verdict: str, confidence: int):
    v = "➡️  YES: Take the bet" if verdict == "BUY" else "❌  NO: Do not take the bet"
    c = f"🤔 Confidence: {confidence}% sure this is the correct decision"
    return v, c

# ----------------- Background stream -----------------
async def stream_loop():
    global bids, asks, best_bid, best_ask
    while True:
        try:
            async with websockets.connect(STREAM_URL, ping_interval=15, ping_timeout=20, ssl=SSL_CTX) as ws:
                print("📡 Connected to Binance streams")
                while True:
                    data = json.loads(await ws.recv())
                    s, d = data.get("stream", ""), data.get("data", {})
                    if s.endswith("@depth20@100ms"):
                        rb, ra = d.get("bids", []), d.get("asks", [])
                        bids[:] = [(float(p), float(q)) for p, q in rb if float(q) > 0]
                        asks[:] = [(float(p), float(q)) for p, q in ra if float(q) > 0]
                        if bids: best_bid = bids[0][0]
                        if asks: best_ask = asks[0][0]
                    elif s.endswith("@kline_1m"):
                        k = d.get("k", {})
                        if k.get("x", False): k_close.append(float(k["c"]))
                    elif s.endswith("@forceOrder"):
                        o = d.get("o", {})
                        px = float(o.get("ap", o.get("p", 0.0))); qty = float(o.get("q", 0.0))
                        side = "BUY" if o.get("S") == "BUY" else "SELL"
                        liq_events.append((now_utc(), px, qty, side))
        except Exception as e:
            print("Stream error:", e)
            await asyncio.sleep(2)

@app.on_event("startup")
async def _startup():
    asyncio.create_task(stream_loop())

# ----------------- API -----------------
@app.get("/health")
def health():
    mid = (best_bid + best_ask) / 2.0 if best_bid and best_ask else None
    return {"ok": True, "mid": mid, "closes": len(k_close), "liqs": len(liq_events)}

@app.post("/api/range")
def api_range(payload: Dict[str, Any]):
    try:
        low = float(payload["low"]); high = float(payload["high"]); minutes = int(payload["minutes"])
    except Exception:
        raise HTTPException(400, "Provide JSON: {low, high, minutes}")
    price_now = (best_bid + best_ask) / 2.0 if best_bid and best_ask else None
    if not price_now: raise HTTPException(503, "Price not ready, try again in a few seconds.")
    verdict, conf, reasons, d_low, d_high = decide_between(low, high, price_now)
    vline, cline = verdict_lines(verdict, conf)
    return {"now": now_utc().isoformat(), "price": price_now, "verdict": verdict,
            "confidence": conf, "verdict_line": vline, "confidence_line": cline, "reasons": reasons}

@app.post("/api/at_or_above")
def api_above(payload: Dict[str, Any]):
    try:
        strike = float(payload["strike"]); minutes = int(payload["minutes"])
    except Exception:
        raise HTTPException(400, "Provide JSON: {strike, minutes}")
    price_now = (best_bid + best_ask) / 2.0 if best_bid and best_ask else None
    if not price_now: raise HTTPException(503, "Price not ready, try again in a few seconds.")
    d = decide_bet(strike, price_now)
    verdict = "BUY" if d.side == "YES" else "DON'T BUY"
    vline, cline = verdict_lines(verdict, d.confidence)
    reasons = (["no-trade: " + ", ".join(d.reasons)] if d.side == "NO-TRADE" else d.reasons)
    return {"now": now_utc().isoformat(), "price": price_now, "verdict": verdict,
            "confidence": d.confidence, "verdict_line": vline, "confidence_line": cline, "reasons": reasons}

# ----------------- Frontend (served by FastAPI) -----------------
INDEX_HTML = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"/><meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>EventBot</title>
<style>
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif;margin:24px}
.card{max-width:680px;background:#fafafa;border:1px solid #ddd;border-radius:16px;padding:20px;box-shadow:0 2px 8px rgba(0,0,0,.05)}
.row{display:flex;gap:12px;flex-wrap:wrap}
label{font-size:.9rem;color:#444} input{padding:10px 12px;font-size:1rem;border-radius:10px;border:1px solid #ccc}
button{padding:10px 14px;border-radius:10px;border:none;background:#111;color:#fff;cursor:pointer}
button:disabled{opacity:.5;cursor:not-allowed}
.muted{color:#666;font-size:.9rem} .result{margin-top:14px;padding:12px;border-radius:10px;border:1px dashed #bbb;background:#fff}
.ok{color:#0b7;font-weight:600}.no{color:#c22;font-weight:600}.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
</style>
</head><body>
<h1>EventBot</h1>
<p class="muted">Range or At/Above decisions using live Binance microstructure. Same host — no CORS needed.</p>

<div class="card" style="margin-top:16px">
  <h2>Range bet</h2>
  <div class="row">
    <div><label>Low<br/><input id="low" type="number" step="0.01" placeholder="110500"></label></div>
    <div><label>High<br/><input id="high" type="number" step="0.01" placeholder="110750"></label></div>
    <div><label>Minutes<br/><input id="rngMin" type="number" step="1" placeholder="15"></label></div>
  </div>
  <div style="margin-top:10px"><button id="rngBtn">Evaluate Range</button></div>
  <div id="rngOut" class="result" hidden></div>
</div>

<div class="card" style="margin-top:16px">
  <h2>At or above</h2>
  <div class="row">
    <div><label>Strike<br/><input id="strike" type="number" step="0.01" placeholder="110750"></label></div>
    <div><label>Minutes<br/><input id="dirMin" type="number" step="1" placeholder="15"></label></div>
  </div>
  <div style="margin-top:10px"><button id="dirBtn">Evaluate At/Above</button></div>
  <div id="dirOut" class="result" hidden></div>
</div>

<script>
const API = location.origin;

async function postJSON(path, body){
  const r = await fetch(API + path, {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
  if(!r.ok){ throw new Error(await r.text()); }
  return await r.json();
}
function show(el, data){
  el.hidden=false;
  const ok = data.verdict === 'BUY';
  el.innerHTML = `
    <div><span class="${ok?'ok':'no'}">${data.verdict_line}</span></div>
    <div>${data.confidence_line}</div>
    <div class="muted mono" style="margin-top:6px;">Price: ${Number(data.price).toFixed(2)} • ${new Date(data.now).toLocaleString()}</div>
    <div class="muted" style="margin-top:6px;">Reasons: ${data.reasons.join('; ') || '—'}</div>`;
}

document.getElementById('rngBtn').onclick = async () => {
  const low = parseFloat(document.getElementById('low').value);
  const high = parseFloat(document.getElementById('high').value);
  const minutes = parseInt(document.getElementById('rngMin').value||'15',10);
  const out = document.getElementById('rngOut'); out.hidden=false; out.textContent='Evaluating…';
  try { const data = await postJSON('/api/range', {low, high, minutes}); show(out, data); }
  catch(e){ out.textContent = e.message || String(e); }
};
document.getElementById('dirBtn').onclick = async () => {
  const strike = parseFloat(document.getElementById('strike').value);
  const minutes = parseInt(document.getElementById('dirMin').value||'15',10);
  const out = document.getElementById('dirOut'); out.hidden=false; out.textContent='Evaluating…';
  try { const data = await postJSON('/api/at_or_above', {strike, minutes}); show(out, data); }
  catch(e){ out.textContent = e.message || String(e); }
};
</script>
</body></html>
"""

@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(INDEX_HTML)
