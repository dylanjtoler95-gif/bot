#!/usr/bin/env python3
"""
MBT Trading Dashboard
─────────────────────
Run alongside (or after) the bot to see a live chart + logged trades.

  python dashboard.py

Then open:  http://localhost:5050

No extra libraries needed — uses only Python stdlib + requests.
Reads mbt_trades.csv automatically.
"""

import csv
import json
import os
import threading
import time
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlparse

try:
    import requests
    REQUESTS_OK = True
except ImportError:
    REQUESTS_OK = False

try:
    import yfinance as yf
    import pandas as pd
    YF_OK = True
except ImportError:
    YF_OK = False

TRADE_LOG = "mbt_trades.csv"
PORT      = 5050

# ── Fetch live BTC candles from Binance public API (no key needed) ──────────

def get_candles(interval="5m", limit=120):
    if not REQUESTS_OK:
        return []

    # Map friendly interval names to Binance API strings
    interval_map = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h"}
    api_interval = interval_map.get(interval, "5m")

    # Try Binance US first, fall back to global endpoint
    endpoints = [
        "https://api.binance.us/api/v3/klines",
        "https://api.binance.com/api/v3/klines",
        "https://api1.binance.com/api/v3/klines",
    ]

    for url in endpoints:
        try:
            r   = requests.get(
                url,
                params={"symbol": "BTCUSDT", "interval": api_interval, "limit": limit},
                timeout=8,
            )
            raw = r.json()

            # Binance returns a list of lists on success, dict on error
            if not isinstance(raw, list):
                print(f"  Binance error from {url}: {raw.get('msg', raw)}")
                continue

            if len(raw) == 0:
                continue

            # Each element: [openTime, open, high, low, close, vol, ...]
            candles = []
            for c in raw:
                try:
                    candles.append({
                        "t": int(c[0]),
                        "o": float(c[1]),
                        "h": float(c[2]),
                        "l": float(c[3]),
                        "c": float(c[4]),
                        "v": float(c[5]),
                    })
                except (ValueError, IndexError):
                    continue
            if candles:
                return candles

        except Exception as e:
            print(f"  Candle fetch error ({url}): {e}")
            continue

    # Final fallback: use yfinance if Binance is blocked
    try:
        import yfinance as yf
        period_map = {"1m": "1d", "5m": "5d", "15m": "5d", "1h": "30d"}
        df = yf.Ticker("BTC-USD").history(
            period=period_map.get(interval, "5d"),
            interval=interval,
        )
        if df.empty:
            return []
        df.index = df.index.astype("int64") // 10**6   # ms timestamp
        return [
            {"t": int(ts), "o": row.Open, "h": row.High,
             "l": row.Low,  "c": row.Close, "v": row.Volume}
            for ts, row in df.iterrows()
        ][-limit:]
    except Exception as e:
        print(f"  yfinance fallback error: {e}")
        return []

def get_trades():
    path = Path(TRADE_LOG)
    if not path.exists():
        return []
    try:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


INSTRUMENTS = {
    "MBT": {"name": "Micro Bitcoin",    "tick_val": 0.50, "multiplier": 0.1,  "color": "#ff7a00"},
    "MGC": {"name": "Micro Gold (10oz)","tick_val": 1.00, "multiplier": 10.0, "color": "#FFD700"},
    "MES": {"name": "Micro S&P 500",    "tick_val": 1.25, "multiplier": 5.0,  "color": "#2a85ff"},
}

def get_position():
    """
    Read all open instrument positions.
    Checks both legacy bot_position.json (MBT single-bot)
    and per-instrument position_XXX.json (multi-bot).
    Returns list of position dicts.
    """
    positions = []
    # Legacy single-bot position file
    legacy = Path("bot_position.json")
    if legacy.exists():
        try:
            pos = json.load(open(legacy))
            if not pos.get("instrument"):
                pos["instrument"] = "MBT"
            positions.append(pos)
        except Exception:
            pass
    # Multi-bot per-instrument files
    for inst_key in INSTRUMENTS:
        path = Path(f"position_{inst_key}.json")
        if path.exists():
            try:
                pos = json.load(open(path))
                pos["instrument"] = inst_key
                # Avoid duplicates with legacy file
                if not any(p.get("instrument") == inst_key for p in positions):
                    positions.append(pos)
            except Exception:
                pass
    return positions if positions else None


def get_all_trades():
    """Read trades from all instrument log files."""
    all_trades = []
    # Legacy single MBT file
    for fname in ["mbt_trades.csv", "trades_mbt.csv", "trades_mgc.csv",
                  "trades_mes.csv"]:
        path = Path(fname)
        if path.exists():
            try:
                with open(path, newline="") as f:
                    rows = list(csv.DictReader(f))
                    for r in rows:
                        if "instrument" not in r:
                            r["instrument"] = "MBT"
                    all_trades.extend(rows)
            except Exception:
                pass
    # Sort by timestamp
    all_trades.sort(key=lambda x: x.get("ts",""))
    return all_trades

def get_candles_yahoo(ticker: str, interval: str = "5m", limit: int = 120) -> list:
    """
    Fetch OHLCV candles from Yahoo Finance for Gold/S&P.
    Uses direct requests to Yahoo query API — more reliable than yfinance lib.
    Falls back to yfinance if direct fetch fails.
    """
    # Map intervals to Yahoo Finance format
    range_map    = {"1m":"1d","5m":"5d","15m":"5d","30m":"10d","1h":"30d"}
    range_str    = range_map.get(interval, "5d")

    # Try direct Yahoo Finance API first
    try:
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/"
               f"{ticker}?interval={interval}&range={range_str}")
        r = requests.get(url, headers={"User-Agent":"Mozilla/5.0","Accept":"application/json"},
                         timeout=8)
        data   = r.json()
        result = data.get("chart",{}).get("result",[])
        if result:
            res       = result[0]
            ts_list   = res.get("timestamp",[])
            quotes    = res.get("indicators",{}).get("quote",[{}])[0]
            opens     = quotes.get("open",[])
            highs     = quotes.get("high",[])
            lows      = quotes.get("low",[])
            closes    = quotes.get("close",[])
            volumes   = quotes.get("volume",[])
            candles   = []
            for i, ts in enumerate(ts_list):
                try:
                    o,h,l,c = opens[i],highs[i],lows[i],closes[i]
                    if None in (o,h,l,c): continue
                    if h-l <= 0: continue
                    candles.append({
                        "t": int(ts)*1000, "o":round(float(o),4),
                        "h":round(float(h),4), "l":round(float(l),4),
                        "c":round(float(c),4), "v":int(volumes[i] or 0)
                    })
                except Exception:
                    continue
            if len(candles) >= 10:
                return candles[-limit:]
    except Exception:
        pass

    # Fallback to yfinance library
    if not YF_OK:
        return []
    try:
        period = {"1m":"2d","5m":"7d","15m":"7d","1h":"60d"}.get(interval,"7d")
        df = yf.Ticker(ticker).history(period=period, interval=interval)
        df.index = pd.to_datetime(df.index, utc=True)
        df.columns = [c.lower() for c in df.columns]
        df = df[["open","high","low","close","volume"]].astype(float).dropna().iloc[:-1]
        df = df[(df["high"]-df["low"]) > 0]
        df = df.tail(limit)
        return [{"t": int(ts.timestamp()*1000), "o": round(r.open,4), "h": round(r.high,4),
                 "l": round(r.low,4), "c": round(r.close,4), "v": int(r.volume)}
                for ts, r in df.iterrows()]
    except Exception:
        return []


def get_funding():
    if not REQUESTS_OK:
        return None
    try:
        r = requests.get(
            "https://fapi.binance.com/fapi/v1/premiumIndex?symbol=BTCUSDT",
            timeout=5,
        )
        return float(r.json().get("lastFundingRate", 0)) * 100
    except Exception:
        return None

# ── HTML dashboard (embedded) ────────────────────────────────────────────────

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Multi-Futures Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/luxon@3.4.4/build/global/luxon.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/chartjs-adapter-luxon@1.3.1/dist/chartjs-adapter-luxon.umd.min.js"></script>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  :root{
    --bg:#0b0e11;--surface:#161a1f;--border:#1e2329;--border2:#2b3139;
    --text:#eaeaea;--muted:#5a6272;--amber:#ff7a00;
    --green:#0ecb81;--red:#f6465d;--blue:#2a85ff;--purple:#a855f7;
  }
  body{background:var(--bg);color:var(--text);font-family:'IBM Plex Mono',monospace;font-size:13px;min-height:100vh}

  /* ── TOP BAR ── */
  .topbar{
    display:flex;align-items:center;gap:16px;padding:10px 18px;
    background:var(--surface);border-bottom:1px solid var(--border);
    position:sticky;top:0;z-index:10;
  }
  .topbar-title{font-size:13px;font-weight:600;color:var(--amber);letter-spacing:.04em}
  .topbar-prices{display:flex;gap:20px;flex:1;justify-content:center}
  .price-chip{display:flex;flex-direction:column;align-items:center;gap:1px}
  .price-chip .label{font-size:9px;color:var(--muted);letter-spacing:.06em}
  .price-chip .val{font-size:14px;font-weight:600;transition:color .5s}
  .price-chip .chg{font-size:10px}
  .pos-count{font-size:11px;color:var(--muted)}
  .pos-count span{color:var(--amber);font-weight:600}
  .update-time{font-size:10px;color:var(--muted)}

  /* ── LAYOUT ── */
  .main{display:grid;grid-template-columns:1fr 340px;gap:0;height:calc(100vh - 46px)}
  .left{display:flex;flex-direction:column;overflow:hidden;border-right:1px solid var(--border)}
  .right{display:flex;flex-direction:column;overflow-y:auto;background:var(--surface)}

  /* ── SPARKLINES ROW ── */
  .charts-row{
    display:grid;grid-template-columns:1fr 1fr 1fr;gap:0;
    border-bottom:1px solid var(--border);
    flex-shrink:0;
  }
  .chart-cell{
    padding:12px;border-right:1px solid var(--border);position:relative;
  }
  .chart-cell:last-child{border-right:none}
  .chart-header{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:8px}
  .chart-inst{font-size:11px;font-weight:600;display:flex;align-items:center;gap:6px}
  .chart-dot{width:7px;height:7px;border-radius:50%;flex-shrink:0}
  .chart-price{font-size:15px;font-weight:600}
  .chart-chg{font-size:11px;margin-top:1px}
  .chart-pos{font-size:10px;color:var(--muted);text-align:right}
  .chart-pos.has-pos{color:var(--amber)}
  .sparkline-wrap{height:70px;position:relative}

  /* ── TRADE LOG ── */
  .log-section{flex:1;display:flex;flex-direction:column;overflow:hidden}
  .log-header{
    display:flex;align-items:center;gap:12px;padding:10px 14px;
    border-bottom:1px solid var(--border);flex-shrink:0;
  }
  .log-title{font-size:12px;font-weight:600}
  .filter-tabs{display:flex;gap:0;margin-left:auto}
  .ftab{
    padding:4px 10px;font-size:10px;cursor:pointer;border:1px solid var(--border2);
    background:transparent;color:var(--muted);font-family:inherit;transition:.1s;
  }
  .ftab:first-child{border-radius:3px 0 0 3px}
  .ftab:last-child{border-radius:0 3px 3px 0}
  .ftab.active{background:var(--border2);color:var(--text)}
  .ftab:hover:not(.active){background:var(--border)}
  .tab-stat{
    display:inline-block;margin-left:4px;font-size:9px;
    color:var(--muted);font-weight:400;white-space:nowrap;
  }
  .ftab.active .tab-stat{ color:rgba(255,255,255,.5); }
  .log-table{flex:1;overflow-y:auto}
  .log-table::-webkit-scrollbar{width:3px}
  .log-table::-webkit-scrollbar-thumb{background:var(--border2)}

  /* Trade rows */
  table{width:100%;border-collapse:collapse}
  thead th{
    position:sticky;top:0;background:var(--surface);
    padding:7px 10px;font-size:10px;color:var(--muted);
    font-weight:500;text-align:left;border-bottom:1px solid var(--border);
    white-space:nowrap;
  }
  tbody tr{border-bottom:.5px solid var(--border);transition:background .1s}
  tbody tr:hover{background:rgba(255,255,255,.03)}
  tbody td{padding:7px 10px;font-size:11px;vertical-align:middle}
  .td-inst{display:flex;align-items:center;gap:5px}
  .inst-dot-sm{width:6px;height:6px;border-radius:50%;flex-shrink:0}
  .td-dir{font-weight:600}
  .td-dir.long{color:var(--green)}
  .td-dir.short{color:var(--red)}
  .td-pnl.win{color:var(--green);font-weight:600}
  .td-pnl.loss{color:var(--red);font-weight:600}
  .td-muted{color:var(--muted)}
  .badge-win{background:rgba(14,203,129,.15);color:var(--green);padding:2px 6px;border-radius:3px;font-size:9px;font-weight:600}
  .badge-loss{background:rgba(246,70,93,.15);color:var(--red);padding:2px 6px;border-radius:3px;font-size:9px;font-weight:600}

  /* ── RIGHT PANEL ── */
  .right-section{padding:12px;border-bottom:1px solid var(--border)}
  .right-title{font-size:10px;color:var(--muted);font-weight:600;letter-spacing:.08em;margin-bottom:10px;text-transform:uppercase}

  /* Stats grid */
  .stats-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
  .stat-card{background:var(--bg);border-radius:4px;padding:10px;border:1px solid var(--border)}
  .stat-label{font-size:9px;color:var(--muted);margin-bottom:3px;letter-spacing:.06em}
  .stat-val{font-size:16px;font-weight:600}
  .stat-val.pos{color:var(--green)}
  .stat-val.neg{color:var(--red)}
  .stat-val.neutral{color:var(--text)}

  /* Positions */
  .pos-card{
    background:var(--bg);border-radius:4px;border:1px solid var(--border);
    padding:10px;margin-bottom:8px;
  }
  .pos-card:last-child{margin-bottom:0}
  .pos-card-header{display:flex;align-items:center;gap:8px;margin-bottom:8px}
  .pos-card-name{font-size:11px;font-weight:600;flex:1}
  .pos-card-dir{font-size:9px;font-weight:600;padding:2px 7px;border-radius:3px;letter-spacing:.06em}
  .pos-card-dir.long{background:rgba(14,203,129,.15);color:var(--green)}
  .pos-card-dir.short{background:rgba(246,70,93,.15);color:var(--red)}
  .pos-card-age{font-size:9px;color:var(--muted)}
  .pos-grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px;margin-bottom:8px}
  .pos-item{font-size:9px;color:var(--muted)}
  .pos-item span{display:block;font-size:11px;font-weight:500;color:var(--text);margin-top:1px}
  .pos-item span.green{color:var(--green)}
  .pos-item span.red{color:var(--red)}
  .pos-pnl-row{
    display:flex;justify-content:space-between;align-items:center;
    background:var(--surface);border-radius:3px;padding:5px 8px;font-size:11px;
  }
  .pos-pnl-row .pnl{font-size:13px;font-weight:600}
  .no-pos{color:var(--muted);font-size:11px;text-align:center;padding:16px 0}
  .total-unreal{
    display:flex;justify-content:space-between;align-items:center;
    padding:8px;background:var(--bg);border-radius:4px;
    border:1px solid var(--border);margin-top:8px;font-size:12px;
  }
</style>
</head>
<body>

<!-- TOP BAR -->
<div class="topbar">
  <span class="topbar-title">⬡ MULTI-FUTURES</span>
  <div class="topbar-prices">
    <div class="price-chip">
      <span class="label">MBT · BTC</span>
      <span class="val" id="px_MBT" data-prev="">—</span>
      <span class="chg" id="chg_MBT">—</span>
    </div>
    <div class="price-chip">
      <span class="label">MGC · GOLD</span>
      <span class="val" id="px_MGC" data-prev="">—</span>
      <span class="chg" id="chg_MGC">—</span>
    </div>
    <div class="price-chip">
      <span class="label">MES · S&amp;P</span>
      <span class="val" id="px_MES" data-prev="">—</span>
      <span class="chg" id="chg_MES">—</span>
    </div>
  </div>
  <span class="pos-count">Positions: <span id="openCount">—</span></span>
  <span class="update-time" id="lastUpdate">—</span>
</div>

<!-- MAIN -->
<div class="main">

  <!-- LEFT: charts + trade log -->
  <div class="left">

    <!-- 3 sparkline charts -->
    <div class="charts-row">
      <div class="chart-cell" id="cell_MBT">
        <div class="chart-header">
          <div>
            <div class="chart-inst"><div class="chart-dot" style="background:#ff7a00"></div>Micro Bitcoin (MBT)</div>
            <div class="chart-price" id="cp_MBT">—</div>
            <div class="chart-chg" id="cc_MBT">—</div>
          </div>
          <div class="chart-pos" id="cpos_MBT">—</div>
        </div>
        <div class="sparkline-wrap"><canvas id="spark_MBT"></canvas></div>
      </div>
      <div class="chart-cell" id="cell_MGC">
        <div class="chart-header">
          <div>
            <div class="chart-inst"><div class="chart-dot" style="background:#FFD700"></div>Micro Gold (MGC)</div>
            <div class="chart-price" id="cp_MGC">—</div>
            <div class="chart-chg" id="cc_MGC">—</div>
          </div>
          <div class="chart-pos" id="cpos_MGC">—</div>
        </div>
        <div class="sparkline-wrap"><canvas id="spark_MGC"></canvas></div>
      </div>
      <div class="chart-cell" id="cell_MES">
        <div class="chart-header">
          <div>
            <div class="chart-inst"><div class="chart-dot" style="background:#2a85ff"></div>Micro S&amp;P 500 (MES)</div>
            <div class="chart-price" id="cp_MES">—</div>
            <div class="chart-chg" id="cc_MES">—</div>
          </div>
          <div class="chart-pos" id="cpos_MES">—</div>
        </div>
        <div class="sparkline-wrap"><canvas id="spark_MES"></canvas></div>
      </div>
    </div>

    <!-- Trade log -->
    <div class="log-section">
      <div class="log-header">
        <span class="log-title">Trade Log</span>
        <span id="tradeCount" style="font-size:10px;color:var(--muted)"></span>
        <div class="filter-tabs" id="filterTabs">
          <button class="ftab active" onclick="setFilter('ALL',this)" data-inst="ALL">
            ALL <span class="tab-stat" id="stat_ALL"></span>
          </button>
          <button class="ftab" onclick="setFilter('MBT',this)" data-inst="MBT">
            <span style="display:inline-block;width:6px;height:6px;border-radius:50%;background:#ff7a00;vertical-align:middle;margin-right:3px"></span>MBT
            <span class="tab-stat" id="stat_MBT"></span>
          </button>
          <button class="ftab" onclick="setFilter('MGC',this)" data-inst="MGC">
            <span style="display:inline-block;width:6px;height:6px;border-radius:50%;background:#FFD700;vertical-align:middle;margin-right:3px"></span>MGC
            <span class="tab-stat" id="stat_MGC"></span>
          </button>
          <button class="ftab" onclick="setFilter('MES',this)" data-inst="MES">
            <span style="display:inline-block;width:6px;height:6px;border-radius:50%;background:#2a85ff;vertical-align:middle;margin-right:3px"></span>MES
            <span class="tab-stat" id="stat_MES"></span>
          </button>
        </div>
      </div>
      <!-- Per-instrument WR summary bar -->
      <div id="instSummaryBar" style="display:flex;gap:0;border-bottom:1px solid var(--border);background:var(--bg);flex-shrink:0"></div>

      <div class="log-table">
        <table>
          <thead>
            <tr>
              <th>Time</th>
              <th>Inst</th>
              <th>Dir</th>
              <th>Entry</th>
              <th>Exit</th>
              <th>Reason</th>
              <th>Conf</th>
              <th>Gross</th>
              <th>Fee</th>
              <th>Net PnL</th>
              <th>Result</th>
            </tr>
          </thead>
          <tbody id="tradeBody">
            <tr><td colspan="11" style="text-align:center;color:var(--muted);padding:24px">No trades yet — run --paper to start</td></tr>
          </tbody>
        </table>
      </div>
    </div>

  </div><!-- /left -->

  <!-- RIGHT: stats + positions -->
  <div class="right">

    <!-- Summary stats -->
    <div class="right-section">
      <div class="right-title">Performance</div>
      <div class="stats-grid">
        <div class="stat-card">
          <div class="stat-label">BALANCE</div>
          <div class="stat-val neutral" id="sBal">$10,000</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">NET P&amp;L</div>
          <div class="stat-val" id="sPnL">—</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">WIN RATE</div>
          <div class="stat-val" id="sWR">—</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">TRADES</div>
          <div class="stat-val neutral" id="sTrades">0</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">AVG WIN</div>
          <div class="stat-val pos" id="sAvgW">—</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">AVG LOSS</div>
          <div class="stat-val neg" id="sAvgL">—</div>
        </div>
      </div>
    </div>

    <!-- Open positions -->
    <div class="right-section" style="flex:1">
      <div class="right-title">Open Positions <span id="posCount2" style="color:var(--amber)"></span></div>
      <div id="positionsEl">
        <div class="no-pos">Bot is flat — no open positions</div>
      </div>
    </div>

  </div><!-- /right -->
</div><!-- /main -->

<script>
// ── Constants ────────────────────────────────────────────────────────────────
const INST = {
  MBT: { name:'Micro BTC',  color:'#ff7a00', mult:0.1,  fmt:0 },
  MGC: { name:'Micro Gold', color:'#FFD700', mult:10.0, fmt:2 },
  MES: { name:'Micro S&P',  color:'#2a85ff', mult:5.0,  fmt:2 },
};
const NAMES = { MBT:'Micro BTC', MGC:'Micro Gold', MES:'Micro S&P' };

// ── Sparkline charts ──────────────────────────────────────────────────────────
const sparks = {};
function initSparks() {
  Object.entries(INST).forEach(([k, cfg]) => {
    const ctx = document.getElementById('spark_'+k).getContext('2d');
    sparks[k] = new Chart(ctx, {
      type: 'line',
      data: { datasets: [{
        data: [], borderColor: cfg.color, borderWidth: 1.5,
        pointRadius: 0, tension: 0.3, fill: true,
        backgroundColor: cfg.color+'18',
      }]},
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { type: 'time', display: false },
          y: { display: false, grace: '5%' },
        },
      },
    });
  });
}
initSparks();

// ── Candle data cache ─────────────────────────────────────────────────────────
const candleCache = { MBT: [], MGC: [], MES: [] };

async function fetchCandles(inst) {
  const tfMap = { MBT: '5m', MGC: '5m', MES: '5m' };
  const tf = tfMap[inst] || '5m';
  const d = await fetch('/api/candles?tf='+tf+'&inst='+inst)
    .then(r=>r.json()).catch(()=>({ candles:[] }));
  return d.candles || [];
}

async function refreshCandles() {
  await Promise.all(Object.keys(INST).map(async k => {
    const candles = await fetchCandles(k);
    if (!candles.length) return;
    candleCache[k] = candles;
    const pts = candles.map(c => ({ x: c.t, y: c.c }));
    sparks[k].data.datasets[0].data = pts;
    sparks[k].update('none');
    // Update price chip and chart header
    const last  = candles[candles.length-1];
    const first = candles[0];
    const chgPct = ((last.c - first.o) / first.o * 100).toFixed(2);
    const chgCol = chgPct >= 0 ? 'var(--green)' : 'var(--red)';
    const fmtPx  = px => px.toLocaleString('en-US',{minimumFractionDigits:INST[k].fmt,maximumFractionDigits:INST[k].fmt});
    document.getElementById('cp_'+k).textContent = fmtPx(last.c);
    document.getElementById('cc_'+k).textContent = (chgPct >= 0 ? '+':'') + chgPct + '%';
    document.getElementById('cc_'+k).style.color = chgCol;
  }));
}

// ── Live price tickers ────────────────────────────────────────────────────────
// Polls /api/prices every 3s — backend fetches BTC (Coinbase) + Gold + S&P (Yahoo)
// No CORS issues since Python handles the external requests server-side

async function tickLivePrices() {
  try {
    const r = await fetch('/api/prices', {cache:'no-store'});
    const d = await r.json();
    const prices = d.prices || {};

    // Update all three price chips with live data
    if (prices.MBT) updatePriceChip('MBT', prices.MBT, 0);
    if (prices.MGC) updatePriceChip('MGC', prices.MGC, 2);
    if (prices.MES) updatePriceChip('MES', prices.MES, 2);

    // Also update sparkline header prices
    if (prices.MBT) {
      document.getElementById('cp_MBT').textContent =
        prices.MBT.toLocaleString('en-US',{minimumFractionDigits:0,maximumFractionDigits:0});
    }
    if (prices.MGC) {
      document.getElementById('cp_MGC').textContent =
        prices.MGC.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
    }
    if (prices.MES) {
      document.getElementById('cp_MES').textContent =
        prices.MES.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
    }

    // Update open position unrealised PnL with fresh prices
    if (window._allPositions?.length) {
      const livePrices = {};
      if (prices.MBT) livePrices.MBT = prices.MBT;
      if (prices.MGC) { livePrices.MGC = prices.MGC; livePrices['1OZ'] = prices.MGC; }
      if (prices.MES) livePrices.MES = prices.MES;
      renderPositions(window._allPositions, livePrices);
    }

  } catch(e) {
    // Fallback: BTC from Coinbase directly if backend is slow
    try {
      const r = await fetch('https://api.coinbase.com/v2/prices/BTC-USD/spot',{cache:'no-store'});
      const d = await r.json();
      if (d.data?.amount) updatePriceChip('MBT', parseFloat(d.data.amount), 0);
    } catch(_) {}
  }
}

function updatePriceChip(inst, price, dec) {
  if (!price || isNaN(price)) return;
  const el   = document.getElementById('px_'+inst);
  const prev = parseFloat(el.getAttribute('data-prev') || price);
  const fmt  = v => v.toLocaleString('en-US',{minimumFractionDigits:dec,maximumFractionDigits:dec});
  el.textContent = fmt(price);
  el.setAttribute('data-prev', price);
  el.style.color = price > prev ? 'var(--green)' : price < prev ? 'var(--red)' : 'var(--text)';
  el.style.transition = 'color .8s';
  setTimeout(() => { el.style.color = 'var(--text)'; }, 1000);
}

// ── Trade log ─────────────────────────────────────────────────────────────────
let allTrades = [];
let activeFilter = 'ALL';

function _instStats(trades, inst) {
  const rows = inst==='ALL' ? trades : trades.filter(t=>(t.instrument||'MBT')===inst);
  const wins = rows.filter(t=>parseInt(t.win));
  const net  = rows.reduce((s,t)=>s+parseFloat(t.net_pnl||0),0);
  return { n:rows.length, w:wins.length,
           wr: rows.length ? (wins.length/rows.length*100).toFixed(1) : null,
           net: net };
}

function updateTabStats() {
  ['ALL','MBT','MGC','MES'].forEach(inst => {
    const el = document.getElementById('stat_'+inst);
    if (!el) return;
    const s  = _instStats(allTrades, inst);
    if (!s.n) { el.textContent = ''; return; }
    const wr = s.wr ? s.wr+'%' : '—';
    el.textContent = s.n+' · '+wr;
  });
}

function updateSummaryBar() {
  const bar = document.getElementById('instSummaryBar');
  if (!bar) return;
  const COLS = {MBT:'#ff7a00',MGC:'#FFD700',MES:'#2a85ff','1OZ':'#FFA500'};
  const NAMES= {MBT:'MBT',MGC:'MGC',MES:'MES'};
  const insts = [...new Set(allTrades.map(t=>t.instrument||'MBT'))];
  if (!insts.length) { bar.innerHTML=''; return; }

  bar.innerHTML = insts.map(inst => {
    const s   = _instStats(allTrades, inst);
    const wr  = s.wr ? parseFloat(s.wr) : 0;
    const col = COLS[inst]||'#888';
    const wrCol = wr>=50?'var(--green)':wr>=33?'var(--amber)':'var(--red)';
    const netCol= s.net>=0?'var(--green)':'var(--red)';
    return `<div style="flex:1;padding:6px 10px;border-right:1px solid var(--border);text-align:center">
      <div style="font-size:9px;color:var(--muted);margin-bottom:2px">
        <span style="display:inline-block;width:5px;height:5px;border-radius:50%;background:${col};margin-right:3px;vertical-align:middle"></span>${NAMES[inst]}
      </div>
      <div style="display:flex;justify-content:center;gap:10px;align-items:baseline">
        <span style="font-size:13px;font-weight:600;color:${wrCol}">${s.wr||'—'}%</span>
        <span style="font-size:10px;color:var(--muted)">${s.w}W/${s.n-s.w}L</span>
      </div>
      <div style="font-size:10px;color:${netCol};margin-top:1px">${s.net>=0?'+':''}$${s.net.toFixed(2)}</div>
    </div>`;
  }).join('');
}

function setFilter(inst, btn) {
  activeFilter = inst;
  document.querySelectorAll('.ftab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderTrades();
}

function renderTrades() {
  const body = document.getElementById('tradeBody');
  const filtered = activeFilter === 'ALL' ? allTrades
    : allTrades.filter(t => (t.instrument||'MBT') === activeFilter);

  const stats = _instStats(allTrades, activeFilter);
  const wrStr = stats.wr ? stats.wr+'% WR' : '';
  document.getElementById('tradeCount').textContent =
    filtered.length + ' trade' + (filtered.length!==1?'s':'') + (wrStr?' · '+wrStr:'');

  updateTabStats();
  updateSummaryBar();

  if (!filtered.length) {
    body.innerHTML = `<tr><td colspan="11" style="text-align:center;color:var(--muted);padding:24px">No trades yet</td></tr>`;
    return;
  }

  const COLORS = { MBT:'#ff7a00', MGC:'#FFD700', MES:'#2a85ff' };
  const rows = [...filtered].reverse().map(t => {
    const inst   = t.instrument || 'MBT';
    const color  = COLORS[inst] || '#888';
    const dir    = (t.direction||'LONG');
    const net    = parseFloat(t.net_pnl || t.pnl_dollar || 0);
    const gross  = parseFloat(t.pnl_dollar || 0);
    const fee    = parseFloat(t.fee || 0);
    const win    = parseInt(t.win);
    const conf   = (parseFloat(t.confidence||0)*100).toFixed(0)+'%';
    const ts     = new Date(t.ts);
    const timeStr= ts.toLocaleDateString('en-US',{month:'short',day:'numeric'})+' '
                  +ts.toLocaleTimeString('en-US',{hour:'2-digit',minute:'2-digit'});
    const fmt    = v => '$'+Math.abs(v).toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
    const fmtPx  = v => parseFloat(v).toLocaleString('en-US',{minimumFractionDigits:0,maximumFractionDigits:2});
    return `<tr>
      <td class="td-muted" style="white-space:nowrap">${timeStr}</td>
      <td><div class="td-inst"><div class="inst-dot-sm" style="background:${color}"></div>${NAMES[inst]||inst}</div></td>
      <td class="td-dir ${dir.toLowerCase()}">${dir}</td>
      <td class="td-muted">${fmtPx(t.entry||0)}</td>
      <td class="td-muted">${fmtPx(t.exit_price||0)}</td>
      <td class="td-muted">${t.exit_reason||'—'}</td>
      <td class="td-muted">${conf}</td>
      <td class="td-muted">${gross>=0?'+':''}${fmt(gross)}</td>
      <td class="td-muted">-${fmt(fee)}</td>
      <td class="td-pnl ${win?'win':'loss'}">${net>=0?'+':''}${fmt(net)}</td>
      <td>${win?'<span class="badge-win">WIN</span>':'<span class="badge-loss">LOSS</span>'}</td>
    </tr>`;
  }).join('');
  body.innerHTML = rows;
}

// ── Stats ─────────────────────────────────────────────────────────────────────
function renderStats(trades) {
  const wins   = trades.filter(t => parseInt(t.win));
  const losses = trades.filter(t => !parseInt(t.win));
  const net    = trades.reduce((s,t) => s + parseFloat(t.net_pnl||t.pnl_dollar||0), 0);
  const wr     = trades.length ? (wins.length/trades.length*100).toFixed(1) : null;
  const avgW   = wins.length   ? wins.reduce((s,t)=>s+parseFloat(t.net_pnl||0),0)/wins.length : 0;
  const avgL   = losses.length ? losses.reduce((s,t)=>s+parseFloat(t.net_pnl||0),0)/losses.length : 0;

  document.getElementById('sBal').textContent    = '$'+(10000+net).toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
  document.getElementById('sPnL').textContent    = (net>=0?'+':'')+'$'+Math.abs(net).toFixed(2);
  document.getElementById('sPnL').className      = 'stat-val '+(net>=0?'pos':'neg');
  document.getElementById('sWR').textContent     = wr ? wr+'%' : '—';
  document.getElementById('sWR').className       = 'stat-val '+(wr>=50?'pos':'neg');
  document.getElementById('sTrades').textContent = trades.length;
  document.getElementById('sAvgW').textContent   = wins.length   ? '+$'+avgW.toFixed(2) : '—';
  document.getElementById('sAvgL').textContent   = losses.length ? '$'+avgL.toFixed(2)  : '—';
}

// ── Positions ─────────────────────────────────────────────────────────────────
function renderPositions(positions, livePrices) {
  const el = document.getElementById('positionsEl');
  document.getElementById('posCount2').textContent = positions.length ? '('+positions.length+')' : '';
  document.getElementById('openCount').textContent = positions.length || '0';

  // Update per-chart position badges
  Object.keys(INST).forEach(k => {
    const posEl = document.getElementById('cpos_'+k);
    const p = positions.find(p => p.instrument === k);
    if (p) {
      posEl.textContent = p.direction + ' @ ' + parseFloat(p.entry).toFixed(INST[k].fmt);
      posEl.className = 'chart-pos has-pos';
    } else {
      posEl.textContent = 'FLAT';
      posEl.className = 'chart-pos';
    }
  });

  if (!positions.length) {
    el.innerHTML = '<div class="no-pos">Bot is flat — no open positions</div>';
    return;
  }

  const MULT  = { MBT:0.1, MGC:10.0, MES:5.0 };
  const COLORS = { MBT:'#ff7a00', MGC:'#FFD700', MES:'#2a85ff' };
  let totalNet = 0;

  const cards = positions.map(pos => {
    const inst  = pos.instrument || 'MBT';
    const dir   = (pos.direction || 'LONG').toUpperCase();
    const entry = parseFloat(pos.entry || 0);
    const sl    = parseFloat(pos.stop  || 0);
    const tp    = parseFloat(pos.take  || 0);
    const fee   = parseFloat(pos.fee   || 2.34);
    const mult  = MULT[inst]   || 0.1;
    const color = COLORS[inst] || '#888';
    const live  = livePrices[inst] || (candleCache[inst]?.at(-1)?.c) || entry;
    const gross = dir==='LONG' ? (live-entry)*mult : (entry-live)*mult;
    const net   = gross - fee;
    totalNet   += net;
    const dec   = INST[inst]?.fmt ?? 0;
    const fmt   = v => v.toLocaleString('en-US',{minimumFractionDigits:dec,maximumFractionDigits:dec});
    const dsl   = dir==='LONG' ? live-sl : sl-live;
    const dtp   = dir==='LONG' ? tp-live : live-tp;
    const age   = (() => {
      if (!pos.opened) return '';
      const s = Math.round((Date.now()-new Date(pos.opened).getTime())/1000);
      return s<60 ? s+'s' : s<3600 ? Math.round(s/60)+'m' : Math.round(s/3600)+'h';
    })();
    return `<div class="pos-card">
      <div class="pos-card-header">
        <div class="inst-dot-sm" style="background:${color}"></div>
        <span class="pos-card-name">${NAMES[inst]||inst}</span>
        <span class="pos-card-dir ${dir.toLowerCase()}">${dir}</span>
        <span class="pos-card-age">${age}</span>
      </div>
      <div class="pos-grid">
        <div class="pos-item">Entry<span>${fmt(entry)}</span></div>
        <div class="pos-item">Stop<span class="red">${fmt(sl)}</span></div>
        <div class="pos-item">Target<span class="green">${fmt(tp)}</span></div>
        <div class="pos-item">Live<span>${fmt(live)}</span></div>
        <div class="pos-item">→ SL<span class="${dsl>0?'green':'red'}">${dsl.toFixed(dec)} pts</span></div>
        <div class="pos-item">→ TP<span class="${dtp>0?'green':'red'}">${dtp.toFixed(dec)} pts</span></div>
      </div>
      <div class="pos-pnl-row">
        <span style="font-size:10px;color:var(--muted)">Unrealised <span style="font-size:9px">(${(parseFloat(pos.confidence||0)*100).toFixed(0)}% conf)</span></span>
        <span class="pnl" style="color:${net>=0?'var(--green)':'var(--red)'}">${net>=0?'+':''}$${net.toFixed(2)}</span>
      </div>
    </div>`;
  }).join('');

  const totalRow = positions.length > 1
    ? `<div class="total-unreal"><span style="color:var(--muted)">Total unrealised</span>
       <span style="font-weight:600;color:${totalNet>=0?'var(--green)':'var(--red)'}">${totalNet>=0?'+':''}$${totalNet.toFixed(2)}</span></div>`
    : '';

  el.innerHTML = cards + totalRow;
}

// ── Main refresh ──────────────────────────────────────────────────────────────
async function refresh() {
  try {
    const t = await fetch('/api/trades').then(r=>r.json());
    allTrades = t.trades || [];
    const positions  = t.positions  || (t.position ? [t.position] : []);
    const livePrices = t.live_prices || {};

    renderTrades();
    renderStats(allTrades);
    renderPositions(positions, livePrices);

    document.getElementById('lastUpdate').textContent =
      'Updated ' + new Date().toLocaleTimeString();
  } catch(e) {
    document.getElementById('lastUpdate').textContent = 'Error: '+e.message;
  }
}

// ── Boot ──────────────────────────────────────────────────────────────────────
refresh();
refreshCandles();
tickLivePrices();
setInterval(refresh,         10000);   // full data refresh every 10s
setInterval(refreshCandles,  30000);   // candles every 30s (slower — less API load)
setInterval(tickLivePrices,  3000);    // live BTC price every 3s
</script>
</body>
</html>
"""

# ── HTTP Server ──────────────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass   # suppress request logs

    def handle_error(self, request, client_address):
        pass   # suppress noisy WinError 10053 / connection aborted errors

    def do_GET(self):
        path = urlparse(self.path).path

        if path == "/":
            self._send(200, "text/html", HTML.encode())

        elif path == "/api/candles":
            from urllib.parse import parse_qs
            qs = parse_qs(urlparse(self.path).query)
            interval = qs.get("tf",   ["5m"])[0]
            inst     = qs.get("inst", ["MBT"])[0].upper()
            limit    = {"1m": 120, "5m": 120, "15m": 100, "1h": 96}.get(interval, 120)
            if inst == "MGC":
                candles = get_candles_yahoo("GC=F", interval=interval, limit=limit)
            elif inst == "MES":
                candles = get_candles_yahoo("ES=F", interval=interval, limit=limit)
            else:
                candles = get_candles(interval=interval, limit=limit)   # BTC default
            funding = get_funding() if inst == "MBT" else 0
            payload = json.dumps({"candles": candles, "funding": funding})
            self._send(200, "application/json", payload.encode())

        elif path == "/api/prices":
            # Fast multi-instrument live prices — called every 3s by frontend
            prices = {}

            # BTC — Coinbase primary, Binance US fallback
            for url, key in [
                ("https://api.coinbase.com/v2/prices/BTC-USD/spot", "coinbase"),
                ("https://api.binance.us/api/v3/ticker/price?symbol=BTCUSDT", "binance"),
            ]:
                try:
                    r = requests.get(url, timeout=4)
                    d = r.json()
                    p = float(d.get("data",{}).get("amount") or d.get("price",0))
                    if p > 0:
                        prices["MBT"] = p
                        break
                except Exception:
                    continue

            # Gold and S&P — use Yahoo Finance query2 API directly via requests
            # More reliable than yfinance for live prices, no CORS issue server-side
            yahoo_tickers = {
                "MGC": ["GC=F", "MGC=F"],
                "MES": ["MES=F", "ES=F", "^GSPC"],
            }
            for inst, tickers in yahoo_tickers.items():
                for ticker in tickers:
                    try:
                        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/"
                               f"{ticker}?interval=1m&range=1d")
                        r2 = requests.get(url, headers={
                            "User-Agent": "Mozilla/5.0",
                            "Accept": "application/json",
                        }, timeout=6)
                        data = r2.json()
                        meta = data.get("chart",{}).get("result",[{}])[0].get("meta",{})
                        price = meta.get("regularMarketPrice") or meta.get("previousClose")
                        if price and float(price) > 0:
                            prices[inst] = float(price)
                            break
                    except Exception:
                        continue

            payload = json.dumps({"prices": prices, "ts": __import__("time").time()})
            self._send(200, "application/json", payload.encode())

        elif path == "/api/price":
            # Legacy BTC-only endpoint — kept for compatibility
            price = None
            for url in ["https://api.coinbase.com/v2/prices/BTC-USD/spot",
                        "https://api.binance.us/api/v3/ticker/price?symbol=BTCUSDT"]:
                try:
                    r    = requests.get(url, timeout=4)
                    data = r.json()
                    price = float(data.get("data",{}).get("amount") or data.get("price",0)) or None
                    if price: break
                except Exception:
                    continue
            payload = json.dumps({"price": price, "ok": price is not None})
            self._send(200, "application/json", payload.encode())

        elif path == "/api/trades":
            trades    = get_all_trades()
            positions = get_position()   # list of all open positions or None
            balance   = 10_000.0
            # Compute live prices for open positions
            live_prices = {}
            if positions:
                for pos in positions:
                    inst = pos.get("instrument","MBT")
                    try:
                        if inst == "MBT":
                            r = requests.get(
                                "https://api.coinbase.com/v2/prices/BTC-USD/spot",
                                timeout=3)
                            live_prices[inst] = float(r.json()["data"]["amount"])
                        else:
                            yticker = {"MGC":"GC=F","MES":"ES=F"}.get(inst,"")
                            if yticker and YF_OK:
                                import yfinance as yf
                                live_prices[inst] = float(
                                    yf.Ticker(yticker).history(period="1d",interval="1m")
                                    ["Close"].iloc[-1])
                    except Exception:
                        pass
            payload = json.dumps({
                "trades"     : trades,
                "balance"    : balance,
                "position"   : positions[0] if positions and len(positions)==1 else None,
                "positions"  : positions or [],   # all open positions
                "live_prices": live_prices,
            })
            self._send(200, "application/json", payload.encode())

        else:
            self._send(404, "text/plain", b"Not found")

    def _send(self, code, content_type, body):
        try:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass   # browser closed tab / refreshed mid-response — harmless


class _SilentServer(HTTPServer):
    """Suppress WinError 10053 / broken pipe tracebacks in the console."""
    def handle_error(self, request, client_address):
        import sys
        exc = sys.exc_info()[1]
        # Only suppress connection-related errors — let real errors through
        if isinstance(exc, (BrokenPipeError, ConnectionAbortedError,
                            ConnectionResetError, OSError)):
            return
        super().handle_error(request, client_address)


def run():
    server = _SilentServer(("localhost", PORT), Handler)
    url    = f"http://localhost:{PORT}"

    print(f"""
  ╔═══════════════════════════════════════════════════╗
  ║   MBT TRADING DASHBOARD                           ║
  ╚═══════════════════════════════════════════════════╝

  Dashboard running at:  {url}
  Trade log:             {TRADE_LOG}
  Auto-refreshes every 15 seconds.

  Press Ctrl+C to stop.
    """)

    # Auto-open browser after short delay
    def _open():
        time.sleep(1.2)
        webbrowser.open(url)
    threading.Thread(target=_open, daemon=True).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Dashboard stopped.")

if __name__ == "__main__":
    run()
