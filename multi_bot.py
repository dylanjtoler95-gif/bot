#!/usr/bin/env python3
"""
╔═══════════════════════════════════════════════════════════════════════════╗
║   MULTI-FUTURES ONE-TOUCH BOT                                            ║
║   Trades: MBT (Micro BTC) + MGC (Micro Gold) + MES (Micro S&P 500)     ║
║                                                                           ║
║  INSTALL:                                                                 ║
║    python -m pip install pandas numpy scikit-learn requests joblib yfinance
║                                                                           ║
║  RUN:                                                                     ║
║    python multi_bot.py --train    train ML models for all instruments    ║
║    python multi_bot.py --paper    paper trade all instruments             ║
║    python multi_bot.py --status   show live signals for all instruments   ║
║    python multi_bot.py --live     live trading via IB TWS                 ║
║    python multi_bot.py --instrument MBT   trade one instrument only       ║
╚═══════════════════════════════════════════════════════════════════════════╝

CONTRACT SPECS:
  MBT  — Micro Bitcoin       0.1 BTC   tick=$0.50  margin~$2,800  24/7
  MGC  — Micro Gold (10oz)   10 oz     tick=$1.00  margin~$1,870  Sun-Fri
  MES  — Micro S&P 500       $5×index  tick=$1.25  margin~$2,455  Sun-Fri

DISCLAIMER: Futures trading involves substantial risk of loss.
Always paper trade first. Never risk money you cannot afford to lose.
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

try:
    import yfinance as yf
    YF_OK = True
except ImportError:
    YF_OK = False
    print("yfinance not found. Run: python -m pip install yfinance")

try:
    from ib_insync import IB, Future, util
    IB_OK = True
except ImportError:
    IB_OK = False

# ═══════════════════════════════════════════════════════════════════════════════
# ██  INSTRUMENT DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════════════

INSTRUMENTS = {
    "MBT": {
        "name"          : "Micro Bitcoin",
        "symbol"        : "MBT",
        "exchange"      : "CME",
        "sec_type"      : "FUT",
        "currency"      : "USD",
        "multiplier"    : 0.1,
        "tick_size"     : 5.0,
        "tick_value"    : 0.50,
        "init_margin"   : 2800,
        "fee_per_rt"    : 2.34,
        "min_profit_ticks": 10,
        "label_target_pct": 0.0003,
        "label_lookahead" : 3,
        "min_confidence"  : 0.58,
        "signal_prob_floor": 0.54,
        "signal_edge_min" : 0.04,
        "min_train_bars"  : 5000,
        "yahoo_ticker"  : "BTC-USD",
        "yahoo_interval": "1m",
        "yahoo_period"  : "2d",
        "coinbase_product": "BTC-USD",
        "granularity"   : 60,
        "price_source"  : "coinbase",
        "expiry_type"   : "monthly",
        "trading_hours" : "24/7",
        "model_path"    : "model_mbt.pkl",
        "log_file"      : "trades_mbt.csv",
    },
    "MGC": {
        "name"          : "Micro Gold (10 oz)",
        "symbol"        : "MGC",
        "exchange"      : "COMEX",
        "sec_type"      : "FUT",
        "currency"      : "USD",
        "multiplier"    : 10.0,
        "tick_size"     : 0.10,
        "tick_value"    : 1.00,
        "init_margin"   : 1870,
        "fee_per_rt"    : 2.60,
        "min_profit_ticks": 6,
        "max_stop_ticks"  : 30,
        "yahoo_ticker"  : "GC=F",
        "yahoo_interval": "1m",
        "yahoo_period"  : "2d",
        "coinbase_product": None,
        "granularity"   : 60,
        "price_source"  : "yahoo",
        "expiry_type"   : "bimonthly",
        "trading_hours" : "sun-fri",
        "model_path"    : "model_mgc.pkl",
        "log_file"      : "trades_mgc.csv",
        "label_target_pct": 0.0002,
        "label_lookahead" : 3,
        "atr_stop_mult"   : 1.5,
        "min_confidence"  : 0.62,
        "signal_prob_floor": 0.53,
        "signal_edge_min" : 0.03,
        "min_train_bars"  : 5000,
    },
    "MES": {
        "name"          : "Micro S&P 500",
        "symbol"        : "MES",
        "exchange"      : "CME",
        "sec_type"      : "FUT",
        "currency"      : "USD",
        "multiplier"    : 5.0,
        "tick_size"     : 0.25,
        "tick_value"    : 1.25,
        "init_margin"   : 2455,
        "fee_per_rt"    : 1.60,
        "min_profit_ticks": 3,
        "max_stop_ticks"  : 20,
        "yahoo_ticker"  : "MES=F",
        "yahoo_interval": "1m",
        "yahoo_period"  : "2d",
        "coinbase_product": None,
        "granularity"   : 60,
        "price_source"  : "yahoo",
        "expiry_type"   : "quarterly",
        "trading_hours" : "sun-fri",
        "model_path"    : "model_mes.pkl",
        "log_file"      : "trades_mes.csv",
        "label_target_pct": 0.00005,
        "label_lookahead" : 3,
        "atr_stop_mult"   : 1.2,
        "min_confidence"  : 0.60,
        "signal_prob_floor": 0.53,
        "signal_edge_min" : 0.03,
        "min_train_bars"  : 5000,
    },
}

# ═══════════════════════════════════════════════════════════════════════════════
# ██  GLOBAL CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

CFG = {
    "ib_host"          : "127.0.0.1",
    "ib_port_paper"    : 7497,
    "ib_port_live"     : 7496,
    "ib_client_id"     : 1,
    "min_confidence"   : 0.65,
    "label_target_pct" : 0.002,
    "label_lookahead"  : 6,
    "retrain_hours"    : 24,
    "risk_pct"         : 0.01,
    "atr_stop_mult"    : 2.0,
    "take_profit_rr"   : 2.0,
    "daily_loss_limit" : 0.03,
    "min_margin_buffer": 1.20,
    "max_stop_ticks"   : 80,
    "funding_long_skip" : 0.05,
    "funding_short_skip": -0.03,
    "atr_pct_min"       : 0,
    "atr_pct_max"       : 99,
    "session_filter"    : False,
    "loop_seconds"     : 62,
    "order_timeout"    : 60,
    "log_file"         : "multi_bot.log",
    "train_assets": {
        "MBT": [
            {"symbol": "BTCUSDT", "start_ms": 1502942400000, "file": "hist_btc.csv"},
        ],
        "MGC": [
            {"symbol": "XAUUSDT", "start_ms": 1502942400000, "file": "hist_xau.csv"},
        ],
        "MES": [
            {"symbol": "SPXUSDT", "start_ms": 1546300800000, "file": None},
        ],
    },
}

FEATURES = [
    "rsi", "macd_line", "macd_signal", "macd_hist",
    "atr_norm", "bb_pct", "bb_width",
    "ema20_norm", "ema50_norm", "ema_trend",
    "obv_slope", "vol_ratio",
    "body_pct", "upper_wick", "lower_wick",
    "vwap_dev", "fvg_bull", "fvg_bear",
]

# ═══════════════════════════════════════════════════════════════════════════════
# ██  ADAPTIVE LEARNING SYSTEM
# ═══════════════════════════════════════════════════════════════════════════════

LOSS_MEMORY_FILE  = "loss_memory.json"
TRADE_MEMORY_FILE = "trade_memory.json"
LEARNING_LOG_FILE = "learning_log.json"
MAX_LOSS_MEMORY   = 30
# FIX 1: Only compare against losses within this rolling window.
# Without this, losses from days ago block today's trades because market
# features in stable/ranging conditions are always cosine-similar.
LOSS_MEMORY_HOURS = 4
SIMILARITY_BLOCK  = 0.85
CONSEC_RETRAIN    = 3
MAX_DAILY_LOSSES  = 6
# FIX 2: Per-instrument cooldown after a loss — 10 bars instead of 3.
# 3 bars on 1-minute data = 3 minutes, far too short to avoid re-entry.
POST_LOSS_COOLDOWN_BARS = 10
MBT_COINBASE_TRAIN_PAGES = 70
TRAINING_WINDOWS = {
    # Yahoo intraday windows are capped. Keep requests inside provider limits
    # so training doesn't emit scary-but-expected fetch errors before fallback.
    "MBT": [("5m", "60d"), ("1h", "730d"), ("1m", "7d")],
    "MGC": [("5m", "60d"), ("15m", "60d"), ("1h", "730d")],
    "MES": [("5m", "60d"), ("15m", "60d"), ("1h", "730d")],
}
YAHOO_PERIOD_LIMIT_DAYS = {
    "1m": 7,
    "2m": 60,
    "5m": 60,
    "15m": 60,
    "30m": 60,
    "60m": 730,
    "90m": 60,
    "1h": 730,
}


def get_similarity_block(inst_key: str) -> float:
    return {"MBT": 0.88, "MGC": 0.82, "MES": 0.82}.get(inst_key, SIMILARITY_BLOCK)


def _period_to_days(period: str) -> int:
    period = period.strip().lower()
    if period.endswith("d"):
        return int(period[:-1])
    if period.endswith("y"):
        return int(period[:-1]) * 365
    raise ValueError(f"Unsupported Yahoo period: {period}")


def normalize_yahoo_window(interval: str, period: str) -> tuple:
    max_days = YAHOO_PERIOD_LIMIT_DAYS.get(interval)
    if max_days is None:
        return interval, period, False

    req_days = _period_to_days(period)
    if req_days <= max_days:
        return interval, period, False

    return interval, f"{max_days}d", True


def save_trade_features(inst_key: str, features: dict, direction: str,
                        confidence: float, outcome: str | None = None):
    try:
        mem = json.load(open(TRADE_MEMORY_FILE)) if Path(TRADE_MEMORY_FILE).exists() else {}
        if inst_key not in mem:
            mem[inst_key] = []
        entry = {
            "ts"        : datetime.now(timezone.utc).isoformat(),
            "direction" : direction,
            "confidence": confidence,
            "outcome"   : outcome,
            "features"  : features,
        }
        mem[inst_key].append(entry)
        mem[inst_key] = mem[inst_key][-100:]
        json.dump(mem, open(TRADE_MEMORY_FILE, "w"))
    except Exception:
        pass


def update_trade_outcome(inst_key: str, outcome: str):
    try:
        if not Path(TRADE_MEMORY_FILE).exists():
            return
        mem = json.load(open(TRADE_MEMORY_FILE))
        trades = mem.get(inst_key, [])
        for i in range(len(trades)-1, -1, -1):
            if trades[i].get("outcome") is None:
                trades[i]["outcome"] = outcome
                break
        json.dump(mem, open(TRADE_MEMORY_FILE, "w"))
    except Exception:
        pass


def _cosine_similarity(a: dict, b: dict) -> float:
    keys = [k for k in a if k in b]
    if not keys:
        return 0.0
    va = np.array([a[k] for k in keys], dtype=float)
    vb = np.array([b[k] for k in keys], dtype=float)
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def is_similar_to_recent_loss(inst_key: str, current_features: dict,
                               direction: str) -> tuple:
    """
    Check if current market conditions are too similar to a recent losing trade.

    FIX: Added a time-window filter (LOSS_MEMORY_HOURS). Previously, all
    historical losses in memory were compared — including losses from days ago.
    In ranging/stable market conditions, features are always cosine-similar,
    so old losses permanently blocked new trades. Now only losses within the
    last LOSS_MEMORY_HOURS are considered.
    """
    try:
        if not Path(TRADE_MEMORY_FILE).exists():
            return False, "no memory", 0.0
        mem    = json.load(open(TRADE_MEMORY_FILE))
        trades = mem.get(inst_key, [])

        # Only look at losses within the rolling time window
        cutoff_ts = (datetime.now(timezone.utc) - timedelta(hours=LOSS_MEMORY_HOURS)).isoformat()
        losses = [
            t for t in trades[-20:]
            if t.get("outcome") == "loss"
            and t.get("direction") == direction
            and t.get("ts", "") >= cutoff_ts
        ]
        if not losses:
            return False, f"no recent losses in last {LOSS_MEMORY_HOURS}h", 0.0

        sims = [_cosine_similarity(current_features, l["features"]) for l in losses]
        max_sim = max(sims)
        sim_threshold = get_similarity_block(inst_key)
        if max_sim >= sim_threshold:
            return True, f"similar to recent loss ({max_sim:.2%} >= {sim_threshold:.0%})", max_sim
        return False, f"distinct from losses (max_sim={max_sim:.2%})", max_sim
    except Exception as e:
        return False, f"memory check error: {e}", 0.0


def get_adaptive_confidence(inst_key: str, base_confidence: float) -> float:
    try:
        if not Path(TRADE_MEMORY_FILE).exists():
            return base_confidence
        mem    = json.load(open(TRADE_MEMORY_FILE))
        trades = mem.get(inst_key, [])
        closed = [t for t in trades if t.get("outcome") in ("win","loss")]
        if not closed:
            return base_confidence
        streak = 0
        last_outcome = None
        for t in reversed(closed):
            o = t.get("outcome")
            if last_outcome is None:
                last_outcome = o
                streak = 1
            elif o == last_outcome:
                streak += 1
            else:
                break
        if last_outcome == "loss":
            adj = {1: 0.0, 2: 0.03, 3: 0.06}.get(streak, 0.10)
            new_conf = min(base_confidence + adj, 0.85)
            if adj > 0:
                log.info("[%s] Adaptive conf: +%.2f after %d consecutive losses → %.2f",
                         inst_key, adj, streak, new_conf)
            return new_conf
        elif last_outcome == "win" and streak >= 2:
            adj = min(streak * 0.01, 0.05)
            new_conf = max(base_confidence - adj, base_confidence - 0.05)
            log.info("[%s] Adaptive conf: -%.2f after %d consecutive wins → %.2f",
                     inst_key, adj, streak, new_conf)
            return new_conf
        return base_confidence
    except Exception:
        return base_confidence


def should_force_retrain(inst_key: str) -> bool:
    try:
        if not Path(TRADE_MEMORY_FILE).exists():
            return False
        mem    = json.load(open(TRADE_MEMORY_FILE))
        trades = mem.get(inst_key, [])
        closed = [t for t in trades if t.get("outcome") in ("win","loss")]
        if len(closed) < CONSEC_RETRAIN:
            return False
        recent = [t["outcome"] for t in closed[-CONSEC_RETRAIN:]]
        return all(o == "loss" for o in recent)
    except Exception:
        return False


# ═══════════════════════════════════════════════════════════════════════════════
# ██  LOGGING
# ═══════════════════════════════════════════════════════════════════════════════

def setup_logging():
    fmt = "%(asctime)s | %(levelname)-7s | %(message)s"
    logging.basicConfig(
        level=logging.INFO, format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(CFG["log_file"]),
        ],
    )
    for lib in ("ib_insync", "urllib3", "requests", "yfinance"):
        logging.getLogger(lib).setLevel(logging.WARNING)

log = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# ██  PURE PANDAS/NUMPY INDICATORS
# ═══════════════════════════════════════════════════════════════════════════════

def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()

def _rsi(close: pd.Series, n=14) -> pd.Series:
    d = close.diff()
    ag = d.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    al = (-d).clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    return 100 - 100 / (1 + ag / (al + 1e-9))

def _macd(close: pd.Series, fast=12, slow=26, sig=9):
    line   = _ema(close, fast) - _ema(close, slow)
    signal = _ema(line, sig)
    return line, signal, line - signal

def _atr(high, low, close, n=14) -> pd.Series:
    tr = pd.concat([high-low, (high-close.shift(1)).abs(),
                    (low-close.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()

def _bollinger(close, n=20, ndev=2.0):
    mid = close.rolling(n).mean()
    std = close.rolling(n).std(ddof=0)
    upper, lower = mid+ndev*std, mid-ndev*std
    return upper, mid, lower, (close-lower)/(upper-lower+1e-9), (upper-lower)/(mid+1e-9)

def _obv(close, volume) -> pd.Series:
    return (np.sign(close.diff()).fillna(0) * volume).cumsum()

def _vwap(high, low, close, volume) -> pd.Series:
    tp = (high + low + close) / 3
    return (tp * volume).cumsum() / (volume.cumsum() + 1e-9)

# ═══════════════════════════════════════════════════════════════════════════════
# ██  FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════════

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c, h, l, v, o = df["close"], df["high"], df["low"], df["volume"], df["open"]
    ema20  = _ema(c, 20);  ema50 = _ema(c, 50);  ema200 = _ema(c, 200)
    df["ema20_norm"] = (c - ema20)  / (c + 1e-9)
    df["ema50_norm"] = (c - ema50)  / (c + 1e-9)
    df["ema_trend"]  = np.where((ema20>ema50)&(ema50>ema200), 1,
                        np.where((ema20<ema50)&(ema50<ema200), -1, 0))
    df["rsi"] = _rsi(c)
    df["macd_line"], df["macd_signal"], df["macd_hist"] = _macd(c)
    atr = _atr(h, l, c)
    df["atr"] = atr;  df["atr_norm"] = atr / (c + 1e-9)
    _, _, _, df["bb_pct"], df["bb_width"] = _bollinger(c)
    obv = _obv(c, v)
    df["obv_slope"] = obv.diff(10) / (obv.abs().rolling(10).mean() + 1e-9)
    df["vol_ratio"]  = v / (v.rolling(20).mean() + 1e-9)
    vwap = _vwap(h, l, c, v)
    df["vwap_dev"]   = (c - vwap) / (vwap + 1e-9)
    rng = h - l + 1e-9
    df["body_pct"]   = (c - o).abs() / rng
    df["upper_wick"] = (h - pd.concat([o,c],axis=1).max(axis=1)) / rng
    df["lower_wick"] = (pd.concat([o,c],axis=1).min(axis=1) - l) / rng
    df["fvg_bull"]   = (h.shift(2) < l).astype(int)
    df["fvg_bear"]   = (l.shift(2) > h).astype(int)
    return df.dropna(subset=FEATURES)


def _build_directional_labels(df: pd.DataFrame, target: float, lookahead: int) -> tuple:
    steps = list(range(1, lookahead + 1))
    future_high = pd.concat(
        [df["high"].shift(-i) for i in steps], axis=1)
    future_low = pd.concat(
        [df["low"].shift(-i) for i in steps], axis=1)
    future_close = pd.concat(
        [df["close"].shift(-i) for i in steps], axis=1)
    future_high.columns = steps
    future_low.columns = steps
    future_close.columns = steps

    up_threshold = df["close"] * (1 + target)
    down_threshold = df["close"] * (1 - target)
    valid = future_close.notna().all(axis=1)
    up_hits = future_high.gt(up_threshold, axis=0)
    down_hits = future_low.lt(down_threshold, axis=0)

    up_any = up_hits.any(axis=1)
    down_any = down_hits.any(axis=1)
    first_up = up_hits.idxmax(axis=1).where(up_any)
    first_down = down_hits.idxmax(axis=1).where(down_any)

    labels = pd.Series(np.nan, index=df.index, dtype=float)
    labels.loc[valid] = 0
    labels.loc[valid & up_any & ~down_any] = 1
    labels.loc[valid & down_any & ~up_any] = -1

    both = valid & up_any & down_any
    first_up_earlier = both & (first_up < first_down)
    first_down_earlier = both & (first_down < first_up)
    labels.loc[first_up_earlier] = 1
    labels.loc[first_down_earlier] = -1

    # If both thresholds are hit inside the same future bar, OHLC data alone
    # cannot tell which side touched first. Treat those cases as FLAT instead
    # of forcing a direction from the close, which turns the target into noise.
    same_bar = both & (first_up == first_down)
    labels.loc[same_bar] = 0
    same_bar_resolved = 0
    same_bar_flat = int(same_bar.sum())

    stats = {
        "two_sided_total": int(both.sum()),
        "first_touch_long": int(first_up_earlier.sum()),
        "first_touch_short": int(first_down_earlier.sum()),
        "same_bar_resolved": same_bar_resolved,
        "same_bar_flat": same_bar_flat,
    }
    return labels, stats


def _log_label_distribution(prefix: str, labels: pd.Series,
                            target: float, lookahead: int,
                            stats: dict | None = None):
    long_pct = (labels == 1).mean() * 100
    short_pct = (labels == -1).mean() * 100
    flat_pct = (labels == 0).mean() * 100
    log.info("%sLabels: long=%.1f%% short=%.1f%% flat=%.1f%%  target=%.4f%%  lookahead=%d bars",
             prefix, long_pct, short_pct, flat_pct, target * 100, lookahead)
    if stats:
        if stats.get("two_sided_total", 0):
            log.info("%sTwo-sided paths: %d  first-touch LONG=%d  first-touch SHORT=%d  same-bar resolved=%d  same-bar flat=%d",
                     prefix,
                     stats.get("two_sided_total", 0),
                     stats.get("first_touch_long", 0),
                     stats.get("first_touch_short", 0),
                     stats.get("same_bar_resolved", 0),
                     stats.get("same_bar_flat", 0))
    if long_pct < 10:
        log.warning("%sLONG label rate %.1f%% is low - model may under-trade longs",
                    prefix, long_pct)
    if short_pct < 10:
        log.warning("%sSHORT label rate %.1f%% is low - model may under-trade shorts",
                    prefix, short_pct)

def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    n       = CFG["label_lookahead"]
    target  = CFG["label_target_pct"]
    df = df.copy()
    df["label"], stats = _build_directional_labels(df, target, n)
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    _log_label_distribution("", df["label"], target, n, stats)
    return df

def log_learning_event(inst_key: str, event_type: str, detail: str):
    try:
        log_data = json.load(open(LEARNING_LOG_FILE)) if Path(LEARNING_LOG_FILE).exists() else []
        log_data.append({
            "ts"      : datetime.now(timezone.utc).isoformat(),
            "inst"    : inst_key,
            "event"   : event_type,
            "detail"  : detail,
        })
        log_data = log_data[-200:]
        json.dump(log_data, open(LEARNING_LOG_FILE, "w"), indent=2)
    except Exception:
        pass


def analyze_losses(inst_key: str) -> dict:
    try:
        if not Path(TRADE_MEMORY_FILE).exists():
            return {}
        mem    = json.load(open(TRADE_MEMORY_FILE))
        trades = mem.get(inst_key, [])
        closed = [t for t in trades if t.get("outcome") in ("win","loss")]
        if len(closed) < 5:
            return {}

        losses = [t for t in closed if t["outcome"] == "loss"]
        wins   = [t for t in closed if t["outcome"] == "win"]

        insights = {}
        loss_longs  = sum(1 for t in losses if t.get("direction") == "LONG")
        loss_shorts = sum(1 for t in losses if t.get("direction") == "SHORT")
        if losses:
            insights["loss_direction_bias"] = "LONG" if loss_longs > loss_shorts else "SHORT"
            insights["loss_long_pct"]       = loss_longs / len(losses) * 100
            insights["loss_short_pct"]      = loss_shorts / len(losses) * 100

        if losses:
            avg_loss_conf = np.mean([t.get("confidence",0) for t in losses[-10:]])
            insights["avg_loss_confidence"] = round(float(avg_loss_conf), 3)
        if wins:
            avg_win_conf  = np.mean([t.get("confidence",0) for t in wins[-10:]])
            insights["avg_win_confidence"]  = round(float(avg_win_conf), 3)

        long_trades  = [t for t in closed if t.get("direction") == "LONG"]
        short_trades = [t for t in closed if t.get("direction") == "SHORT"]
        if long_trades:
            insights["long_wr"]  = round(sum(1 for t in long_trades  if t["outcome"]=="win") / len(long_trades)  * 100, 1)
        if short_trades:
            insights["short_wr"] = round(sum(1 for t in short_trades if t["outcome"]=="win") / len(short_trades) * 100, 1)

        streak, last_out = 0, None
        for t in reversed(closed):
            o = t.get("outcome")
            if last_out is None: last_out = o; streak = 1
            elif o == last_out:  streak += 1
            else: break
        insights["streak"]        = streak
        insights["streak_type"]   = last_out
        insights["total_closed"]  = len(closed)

        return insights
    except Exception as e:
        return {"error": str(e)}


def get_direction_bias_block(inst_key: str, signal: str) -> tuple:
    try:
        insights = analyze_losses(inst_key)
        if not insights:
            return False, "not enough data"

        if signal == "LONG" and "long_wr" in insights:
            if insights["long_wr"] < 25 and insights.get("total_closed", 0) >= 6:
                msg = f"LONG WR={insights['long_wr']:.1f}% < 25% — blocking LONG until model retrains"
                log_learning_event(inst_key, "DIRECTION_BLOCK", msg)
                return True, msg

        if signal == "SHORT" and "short_wr" in insights:
            if insights["short_wr"] < 25 and insights.get("total_closed", 0) >= 6:
                msg = f"SHORT WR={insights['short_wr']:.1f}% < 25% — blocking SHORT until model retrains"
                log_learning_event(inst_key, "DIRECTION_BLOCK", msg)
                return True, msg

        return False, f"direction OK (LONG WR={insights.get('long_wr','?')}%  SHORT WR={insights.get('short_wr','?')}%)"
    except Exception:
        return False, "direction check skipped"


def daily_loss_halt(inst_key: str) -> bool:
    try:
        if not Path(TRADE_MEMORY_FILE).exists():
            return False
        mem    = json.load(open(TRADE_MEMORY_FILE))
        trades = mem.get(inst_key, [])
        today  = datetime.now(timezone.utc).date().isoformat()
        losses_today = sum(1 for t in trades
                          if t.get("outcome") == "loss"
                          and t.get("ts","")[:10] == today)
        if losses_today >= MAX_DAILY_LOSSES:
            log.warning("[%s] Daily loss halt: %d losses today >= %d limit",
                        inst_key, losses_today, MAX_DAILY_LOSSES)
            log_learning_event(inst_key, "DAILY_HALT",
                               f"{losses_today} losses today — resting until tomorrow")
            return True
        return False
    except Exception:
        return False


def print_learning_summary(inst_key: str):
    insights = analyze_losses(inst_key)
    if not insights:
        return
    log.info("[%s] ── Learning Summary ──────────────────────────", inst_key)
    log.info("[%s]   Total closed trades : %d", inst_key, insights.get("total_closed",0))
    log.info("[%s]   LONG  win rate      : %.1f%%", inst_key, insights.get("long_wr",0))
    log.info("[%s]   SHORT win rate      : %.1f%%", inst_key, insights.get("short_wr",0))
    log.info("[%s]   Loss direction bias : %s (%.0f%% of losses)",
             inst_key,
             insights.get("loss_direction_bias","?"),
             insights.get("loss_long_pct" if insights.get("loss_direction_bias")=="LONG"
                          else "loss_short_pct", 0))
    log.info("[%s]   Avg conf at WIN     : %.1f%%", inst_key, insights.get("avg_win_confidence",0)*100)
    log.info("[%s]   Avg conf at LOSS    : %.1f%%", inst_key, insights.get("avg_loss_confidence",0)*100)
    log.info("[%s]   Current streak      : %d %s(s)",
             inst_key, insights.get("streak",0), insights.get("streak_type","?").upper())
    log.info("[%s] ────────────────────────────────────────────────", inst_key)


# ═══════════════════════════════════════════════════════════════════════════════
# ██  DATA FEEDS
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_coinbase(product: str = "BTC-USD", granularity: int = 300) -> pd.DataFrame:
    try:
        url = f"https://api.exchange.coinbase.com/products/{product}/candles?granularity={granularity}"
        r   = requests.get(url, timeout=8)
        raw = r.json()
        if not isinstance(raw, list) or len(raw) < 50:
            return pd.DataFrame()
        raw = list(reversed(raw))
        rows = []
        for c in raw:
            try:
                rows.append({
                    "timestamp": pd.Timestamp(int(c[0]), unit="s", tz="UTC"),
                    "open": float(c[3]), "high": float(c[2]),
                    "low": float(c[1]), "close": float(c[4]), "volume": float(c[5]),
                })
            except Exception:
                continue
        df = pd.DataFrame(rows).set_index("timestamp").astype(float)
        df = df[~df.index.duplicated(keep="last")]
        df = df.dropna().iloc[:-1]
        df = df[(df["high"] - df["low"]) > 0]
        return df
    except Exception as e:
        log.warning("Coinbase fetch failed: %s", e)
        return pd.DataFrame()

TICKER_FALLBACKS = {
    "MBT": ["BTC-USD"],
    "MGC": ["GC=F", "MGC=F"],
    "MES": ["MES=F", "ES=F"],
}

def fetch_yahoo_live(ticker: str, interval: str = "5m", period: str = "7d") -> pd.DataFrame:
    if not YF_OK:
        raise RuntimeError("pip install yfinance")

    tickers_to_try = [ticker]
    for inst_tickers in TICKER_FALLBACKS.values():
        if ticker in inst_tickers:
            tickers_to_try = inst_tickers
            break

    last_err = None
    for t in tickers_to_try:
        try:
            df = yf.Ticker(t).history(period=period, interval=interval)
            if df.empty:
                log.debug("Empty data for %s, trying next ticker", t)
                continue
            df.index   = pd.to_datetime(df.index, utc=True)
            df.columns = [c.lower() for c in df.columns]
            df = df[["open","high","low","close","volume"]].astype(float).dropna().iloc[:-1]
            df = df[(df["high"] - df["low"]) > 0]
            if len(df) >= 10:
                if t != ticker:
                    log.info("Using fallback ticker %s instead of %s", t, ticker)
                return df
        except Exception as e:
            last_err = e
            log.debug("Ticker %s failed: %s", t, e)
            continue

    raise RuntimeError(f"All tickers failed for {ticker}: {last_err}")

def fetch_instrument_candles(inst_key: str) -> pd.DataFrame:
    spec = INSTRUMENTS[inst_key]

    if spec["price_source"] == "coinbase" and spec["coinbase_product"]:
        df = fetch_coinbase(spec["coinbase_product"], spec["granularity"])
        if not df.empty:
            log.info("[%s] Coinbase: %d bars  last=%.2f", inst_key, len(df), df["close"].iloc[-1])
            return df

    ticker = spec["yahoo_ticker"]
    for interval, period in [(spec["yahoo_interval"], spec["yahoo_period"]), ("5m","7d")]:
        try:
            df = fetch_yahoo_live(ticker, interval, period)
            if len(df) >= 50:
                log.info("[%s] Yahoo %s: %d bars  last=%.4f",
                         inst_key, interval, len(df), df["close"].iloc[-1])
                return df
        except Exception as e:
            log.warning("[%s] Yahoo %s failed: %s — trying fallback", inst_key, interval, e)

    log.error("[%s] All candle sources failed.", inst_key)
    return pd.DataFrame()

def fetch_live_price(inst_key: str) -> float | None:
    spec = INSTRUMENTS[inst_key]
    if spec["coinbase_product"]:
        try:
            r = requests.get(
                f"https://api.coinbase.com/v2/prices/{spec['coinbase_product']}/spot",
                timeout=4
            )
            return float(r.json()["data"]["amount"])
        except Exception:
            pass
    try:
        t = yf.Ticker(spec["yahoo_ticker"])
        return float(t.history(period="1d", interval="1m")["Close"].iloc[-1])
    except Exception:
        return None

def fetch_funding_rate() -> float:
    try:
        r = requests.get(
            "https://fapi.binance.com/fapi/v1/premiumIndex?symbol=BTCUSDT", timeout=5)
        return float(r.json().get("lastFundingRate", 0))
    except Exception:
        return 0.0

# ═══════════════════════════════════════════════════════════════════════════════
# ██  ML MODEL
# ═══════════════════════════════════════════════════════════════════════════════

def build_pipeline(y_train: np.ndarray | None = None) -> Pipeline:
    rf  = RandomForestClassifier(
        n_estimators=400, max_depth=7, min_samples_leaf=10,
        max_features="sqrt", class_weight="balanced", n_jobs=-1, random_state=42,
    )
    if y_train is None:
        cal = CalibratedClassifierCV(rf, method="isotonic", cv=3)
        return Pipeline([("scaler", StandardScaler()), ("clf", cal)])

    class_counts = pd.Series(y_train).value_counts()
    if len(class_counts) < 2:
        raise ValueError(f"Need at least 2 classes to train, got {class_counts.to_dict()}")

    min_class_count = int(class_counts.min())
    if min_class_count >= 3:
        cal = CalibratedClassifierCV(rf, method="isotonic", cv=min(3, min_class_count))
        return Pipeline([("scaler", StandardScaler()), ("clf", cal)])

    if min_class_count == 2:
        cal = CalibratedClassifierCV(rf, method="sigmoid", cv=2)
        log.warning("Using 2-fold sigmoid calibration due to scarce class counts: %s",
                    class_counts.to_dict())
        return Pipeline([("scaler", StandardScaler()), ("clf", cal)])

    log.warning("Skipping probability calibration due to scarce class counts: %s",
                class_counts.to_dict())
    return Pipeline([("scaler", StandardScaler()), ("clf", rf)])

def _prediction_confidence(pipe: Pipeline, X: np.ndarray,
                           y_pred: np.ndarray) -> tuple:
    proba = pipe.predict_proba(X)
    classes = [int(c) for c in pipe.classes_]
    class_to_idx = {label: idx for idx, label in enumerate(classes)}
    y_pred = np.asarray(y_pred, dtype=int)

    if set(classes).issubset({0, 1}):
        up_idx = class_to_idx.get(1, len(classes) - 1)
        up_prob = proba[:, up_idx]
        conf = np.where(y_pred == 1, up_prob, 1.0 - up_prob)
        trade_mask = np.ones(len(y_pred), dtype=bool)
        return conf, trade_mask

    conf = np.zeros(len(y_pred), dtype=float)
    for label, idx in class_to_idx.items():
        mask = y_pred == label
        conf[mask] = proba[mask, idx]
    trade_mask = y_pred != 0
    return conf, trade_mask


def _direction_probabilities(pipe: Pipeline, values: np.ndarray) -> tuple:
    proba = pipe.predict_proba(values)[0]
    classes = [int(c) for c in pipe.classes_]
    prob_map = {label: float(prob) for label, prob in zip(classes, proba)}

    if set(classes).issubset({0, 1}):
        long_prob = prob_map.get(1, 0.0)
        return long_prob, 1.0 - long_prob, 0.0, "binary"

    long_prob = prob_map.get(1, 0.0)
    short_prob = prob_map.get(-1, 0.0)
    flat_prob = prob_map.get(0, max(0.0, 1.0 - long_prob - short_prob))
    return long_prob, short_prob, flat_prob, "multiclass"


def train_model(df: pd.DataFrame, model_path: str,
                confidence_floor: float | None = None) -> Pipeline:
    import warnings; warnings.filterwarnings("ignore")
    X     = df[FEATURES].values
    y     = df["label"].values
    split = int(len(X) * 0.70)
    y_train = y[:split]
    pipe  = build_pipeline(y_train)
    pipe.fit(X[:split], y_train)
    y_test = y[split:]
    y_pred = pipe.predict(X[split:])
    log.info("\n%s", classification_report(y_test, y_pred, digits=3, zero_division=0))
    confidence_floor = confidence_floor or CFG["min_confidence"]
    pred_conf, trade_mask = _prediction_confidence(pipe, X[split:], y_pred)
    hc = trade_mask & (pred_conf >= confidence_floor)
    if hc.sum() >= 10:
        wr = (y_pred[hc] == y_test[hc]).mean() * 100
        log.info("High-confidence directional calls: %d  WR=%.1f%%", hc.sum(), wr)
    joblib.dump(pipe, model_path)
    log.info("Model saved -> %s", model_path)
    return pipe

def load_model(model_path: str) -> Pipeline | None:
    if not Path(model_path).exists():
        return None
    return joblib.load(model_path)

def generate_signal(pipe: Pipeline, df: pd.DataFrame, inst_key: str = "MBT") -> tuple:
    spec = INSTRUMENTS[inst_key]
    row = df[FEATURES].iloc[[-1]]
    pred_label = int(pipe.predict(row.values)[0])
    classes = {int(c) for c in pipe.classes_}
    has_flat_class = 0 in classes
    long_prob, short_prob, flat_prob, prob_mode = _direction_probabilities(pipe, row.values)
    base_thr = spec.get("min_confidence", CFG["min_confidence"])
    conf_thr = get_adaptive_confidence(inst_key, base_thr)
    directional_floor = spec.get(
        "signal_prob_floor",
        max(0.51, conf_thr - (0.08 if has_flat_class else 0.10)))
    edge_min = spec.get("signal_edge_min", 0.05 if has_flat_class else 0.03)
    long_edge = long_prob - short_prob
    short_edge = short_prob - long_prob

    r      = df.iloc[-1]
    ema20n = float(r.get("ema20_norm", 0))
    ema50n = float(r.get("ema50_norm", 0))
    rsi    = float(r.get("rsi", 50))
    ema_bearish = ema20n > ema50n
    ema_bullish = ema20n < ema50n

    sig = "FLAT"
    confidence = max(long_prob, short_prob)
    if pred_label == 1:
        if long_prob >= conf_thr or (long_prob >= directional_floor and long_edge >= edge_min):
            sig = "LONG"
            confidence = long_prob
    elif pred_label == -1:
        if short_prob >= conf_thr or (short_prob >= directional_floor and short_edge >= edge_min):
            sig = "SHORT"
            confidence = short_prob
    else:
        # If the classifier predicts FLAT but directional probabilities dominate,
        # allow the stronger side through when it has a clear edge.
        if long_prob >= directional_floor and long_edge >= edge_min and long_prob > flat_prob:
            sig = "LONG"
            confidence = long_prob
        elif short_prob >= directional_floor and short_edge >= edge_min and short_prob > flat_prob:
            sig = "SHORT"
            confidence = short_prob

    if sig == "LONG" and not (ema_bullish or rsi < 60):
        log.info("[%s] LONG filter rejected: ema_bull=%s  RSI=%.1f", inst_key, ema_bullish, rsi)
        sig = "FLAT"
    elif sig == "SHORT" and not (ema_bearish or rsi > 40):
        log.info("[%s] SHORT filter rejected: ema_bear=%s  RSI=%.1f", inst_key, ema_bearish, rsi)
        sig = "FLAT"

    log.info("[%s] Signal: %-5s  pred=%d  P(long)=%.3f  P(short)=%.3f  P(flat)=%.3f  conf=%.3f  floor=%.3f  edge=%.3f",
             inst_key, sig, pred_label, long_prob, short_prob, flat_prob,
             confidence, directional_floor, edge_min)
    return sig, confidence

# ═══════════════════════════════════════════════════════════════════════════════
# ██  RISK MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════

def compute_trade(balance: float, entry: float, atr: float,
                  inst_key: str, direction: str = "LONG") -> dict | None:
    spec = INSTRUMENTS[inst_key]
    tick_val = spec["tick_value"]
    tick_sz  = spec["tick_size"]
    fee      = spec["fee_per_rt"]
    min_ticks= spec["min_profit_ticks"]
    margin   = spec["init_margin"]

    if balance < margin * CFG["min_margin_buffer"]:
        log.warning("[%s] Insufficient margin. bal=$%.2f need=$%.2f",
                    inst_key, balance, margin * CFG["min_margin_buffer"])
        return None

    stop_dist  = atr * CFG["atr_stop_mult"]
    stop_ticks = max(1, int(stop_dist / tick_sz))
    max_ticks  = spec.get("max_stop_ticks", CFG["max_stop_ticks"])
    stop_ticks = min(stop_ticks, max_ticks)
    stop_dist  = stop_ticks * tick_sz
    tp_ticks   = int(stop_ticks * CFG["take_profit_rr"])

    if tp_ticks < min_ticks:
        log.info("[%s] Skip: TP=%d ticks < min %d (fee floor)", inst_key, tp_ticks, min_ticks)
        return None

    if direction == "LONG":
        stop_price = round(entry - stop_dist, 2)
        take_price = round(entry + tp_ticks * tick_sz, 2)
    else:
        stop_price = round(entry + stop_dist, 2)
        take_price = round(entry - tp_ticks * tick_sz, 2)

    stop_dollar_one = stop_ticks * tick_val
    tp_dollar_one   = tp_ticks   * tick_val
    risk_dollars    = balance * CFG["risk_pct"]
    max_contracts_by_risk = max(1, int(risk_dollars / max(stop_dollar_one, 1e-9)))
    max_contracts_by_margin = max(1, int(balance / (margin * CFG["min_margin_buffer"])))
    contracts = max(1, min(max_contracts_by_risk, max_contracts_by_margin))
    stop_dollar = stop_dollar_one * contracts
    tp_dollar   = tp_dollar_one   * contracts
    fee_total   = fee * contracts
    net_profit  = tp_dollar - fee_total

    log.info("[%s] %s x%d  entry=%.4f  SL=%.4f (%d tks $%.2f)  "
             "TP=%.4f (%d tks $%.2f)  risk_budget=$%.2f  net_TP=+$%.2f  fee=$%.2f",
             inst_key, direction, contracts, entry, stop_price, stop_ticks, stop_dollar,
             take_price, tp_ticks, tp_dollar, risk_dollars, net_profit, fee_total)

    return {
        "instrument": inst_key,
        "direction" : direction,
        "contracts" : contracts,
        "entry"     : entry,
        "stop"      : stop_price,
        "take"      : take_price,
        "stop_ticks": stop_ticks,
        "tp_ticks"  : tp_ticks,
        "stop_dollar": stop_dollar,
        "stop_dollar_one": stop_dollar_one,
        "tp_dollar" : tp_dollar,
        "tp_dollar_one": tp_dollar_one,
        "net_profit": net_profit,
        "fee"       : fee_total,
        "fee_one"   : fee,
        "risk_budget": risk_dollars,
    }

def regime_ok(df: pd.DataFrame, inst_key: str) -> tuple:
    row = df.iloc[-1]
    pct = int((df["atr"].iloc[-100:] <= row["atr"]).mean() * 100)
    if pct > CFG["atr_pct_max"]:
        return False, f"vol too high (ATR pct={pct})"
    return True, f"regime OK (ATR pct={pct})"

def trend_ok(df: pd.DataFrame, signal: str) -> tuple:
    row    = df.iloc[-1]
    ema20n = float(row.get("ema20_norm", 0))
    ema50n = float(row.get("ema50_norm", 0))
    ema20_above_ema50 = ema20n < ema50n
    gap_pct = abs(ema20n - ema50n) * 100

    if signal == "LONG":
        if not ema20_above_ema50 and gap_pct > 0.3:
            return False, f"ema20<ema50 gap={gap_pct:.2f}% — skip LONG"
        if ema20n < -0.005:
            return False, f"price {ema20n*100:.2f}% below EMA20 — skip LONG"
    elif signal == "SHORT":
        if ema20_above_ema50 and gap_pct > 0.3:
            return False, f"ema20>ema50 gap={gap_pct:.2f}% — skip SHORT"

    return True, f"trend OK (gap={gap_pct:.2f}%)"

# ═══════════════════════════════════════════════════════════════════════════════
# ██  TRADE LOGGER
# ═══════════════════════════════════════════════════════════════════════════════

_COLS = ["ts", "instrument", "mode", "direction", "contracts", "entry", "sl", "tp",
         "confidence", "exit_price", "exit_reason",
         "pnl_dollar", "fee", "net_pnl", "win"]

def log_trade(trade: dict, log_file: str):
    trade.setdefault("ts", datetime.now(timezone.utc).isoformat())
    write_header = not Path(log_file).exists()
    with open(log_file, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_COLS, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow(trade)
    log.info("[%s] Trade | %s  Net=$%.2f  %s",
             trade.get("instrument","?"), trade.get("direction","?"),
             float(trade.get("net_pnl",0)),
             "WIN" if trade.get("win") else "LOSS")

def print_performance(inst_key: str):
    spec = INSTRUMENTS[inst_key]
    path = Path(spec["log_file"])
    if not path.exists():
        print(f"  [{inst_key}] No trades yet.")
        return
    df = pd.read_csv(path)
    if df.empty:
        print(f"  [{inst_key}] No trades yet.")
        return
    fee_col = "net_pnl" if "net_pnl" in df.columns else "pnl_dollar"
    wins    = df[df["win"]==1]
    losses  = df[df["win"]==0]
    wr      = len(wins)/len(df)*100
    net     = df[fee_col].sum()
    fees    = df["fee"].sum() if "fee" in df.columns else 0
    print(f"\n  [{inst_key}] {spec['name']}")
    print(f"  Trades: {len(df)}  WR: {wr:.1f}%  Net: ${net:.2f}  Fees: -${fees:.2f}")
    if len(wins):
        print(f"  Avg win:  ${wins[fee_col].mean():.2f}")
    if len(losses):
        print(f"  Avg loss: ${losses[fee_col].mean():.2f}")

# ═══════════════════════════════════════════════════════════════════════════════
# ██  PAPER ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

class PaperEngine:
    def __init__(self, balance: float = 10_000.0, inst_key: str = "MBT"):
        self.balance    = balance
        self.inst_key   = inst_key
        self.position   = None
        self.daily_pnl  = 0.0
        self._day       = datetime.now(timezone.utc).date()

    def reset_daily(self):
        today = datetime.now(timezone.utc).date()
        if today != self._day:
            self.daily_pnl = 0.0
            self._day = today

    @property
    def daily_pnl_frac(self):
        return self.daily_pnl / (self.balance + 1e-9)

    def enter(self, params: dict, confidence: float):
        if self.position:
            return
        self.position = {
            "direction" : params["direction"],
            "contracts" : int(params.get("contracts", 1)),
            "entry"     : params["entry"],
            "stop"      : params["stop"],
            "take"      : params["take"],
            "fee"       : params["fee"],
            "confidence": confidence,
            "opened"    : datetime.now(timezone.utc).isoformat(),
        }
        spec = INSTRUMENTS[self.inst_key]
        print(f"\n  [PAPER][{self.inst_key}] ENTER {params['direction']} x{params.get('contracts', 1)}"
              f" @ {params['entry']:.4f}"
              f"  SL={params['stop']:.4f}  TP={params['take']:.4f}"
              f"  risk=${params['stop_dollar']:.2f}\n")
        json.dump({**self.position, "instrument": self.inst_key, "mode": "paper"},
                  open(f"position_{self.inst_key}.json", "w"))

    def update(self, row) -> bool:
        if not self.position:
            return False
        if getattr(self, '_just_closed', False):
            self._just_closed = False
            return False
        now = __import__("time").time()
        if hasattr(self, '_last_close_ts') and (now - self._last_close_ts) < 30:
            return False
        p = self.position

        if hasattr(row, "high"):
            ch, cl = float(row["high"]), float(row["low"])
        else:
            ch = cl = float(row)

        hit = None
        if p["direction"] == "LONG":
            if cl <= p["stop"]:  hit = ("SL", p["stop"])
            elif ch >= p["take"]:hit = ("TP", p["take"])
        else:
            if ch >= p["stop"]:  hit = ("SL", p["stop"])
            elif cl <= p["take"]:hit = ("TP", p["take"])

        if hit:
            reason, exit_px = hit
            contracts = int(p.get("contracts", 1))
            pnl = (exit_px - p["entry"]) * INSTRUMENTS[self.inst_key]["multiplier"] * contracts
            if p["direction"] == "SHORT":
                pnl = -pnl
            fee     = p["fee"]
            net_pnl = pnl - fee
            self.balance   += net_pnl
            self.daily_pnl += net_pnl
            log_trade({
                "instrument" : self.inst_key,
                "mode"       : "paper",
                "direction"  : p["direction"],
                "contracts"  : contracts,
                "entry"      : p["entry"],
                "sl"         : p["stop"],
                "tp"         : p["take"],
                "confidence" : round(p["confidence"], 4),
                "exit_price" : exit_px,
                "exit_reason": reason,
                "pnl_dollar" : round(pnl, 2),
                "fee"        : round(fee, 2),
                "net_pnl"    : round(net_pnl, 2),
                "win"        : int(net_pnl > 0),
            }, INSTRUMENTS[self.inst_key]["log_file"])
            arrow = "WIN" if net_pnl > 0 else "LOSS"
            print(f"\n  {'='*56}")
            print(f"  [PAPER][{self.inst_key}] {reason} @ {exit_px:.4f}")
            print(f"  Gross: ${pnl:+.2f}  Fee: -${fee:.2f}  Net: ${net_pnl:+.2f}  {arrow}")
            print(f"  Balance: ${self.balance:,.2f}")
            print(f"  {'='*56}\n")
            self.position     = None
            self._just_closed = True
            self._last_close_ts = __import__("time").time()
            try:
                pos_file = Path(f"position_{self.inst_key}.json")
                if pos_file.exists():
                    os.remove(pos_file)
            except Exception:
                pass
            return True
        return False

# ═══════════════════════════════════════════════════════════════════════════════
# ██  FAST SL/TP CHECK  (between bars)
# ═══════════════════════════════════════════════════════════════════════════════

def _sleep_with_check(wait: float, engines: dict):
    tick = 15.0
    elapsed = 0.0
    while elapsed < wait:
        chunk = min(tick, wait - elapsed)
        time.sleep(chunk)
        elapsed += chunk
        for inst_key, paper in engines.items():
            if not paper or not paper.position:
                continue
            price = fetch_live_price(inst_key)
            if price is None:
                continue
            p = paper.position
            hit = None
            if p["direction"] == "LONG":
                if price <= p["stop"]:  hit = ("SL", p["stop"])
                elif price >= p["take"]: hit = ("TP", p["take"])
            else:
                if price >= p["stop"]:  hit = ("SL", p["stop"])
                elif price <= p["take"]: hit = ("TP", p["take"])
            if hit:
                log.info("[%s] Intrabar %s @ $%.4f", inst_key, hit[0], price)
                fake = pd.Series({
                    "high"  : hit[1] if p["direction"]=="LONG" and hit[0]=="TP" else price+1,
                    "low"   : hit[1] if p["direction"]=="LONG" and hit[0]=="SL" else price-1,
                    "close" : hit[1],
                })
                paper.update(fake)

# ═══════════════════════════════════════════════════════════════════════════════
# ██  TRAINING
# ═══════════════════════════════════════════════════════════════════════════════

def add_labels_for(df: pd.DataFrame, inst_key: str) -> pd.DataFrame:
    spec        = INSTRUMENTS[inst_key]
    target      = spec.get("label_target_pct", CFG["label_target_pct"])
    n           = spec.get("label_lookahead",  CFG["label_lookahead"])
    df = df.copy()
    df["label"], stats = _build_directional_labels(df, target, n)
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    _log_label_distribution(f"[{inst_key}] ", df["label"], target, n, stats)
    return df


def run_train(instruments: list = None):
    log.info("=== TRAINING ALL INSTRUMENTS ===")
    if instruments is None:
        instruments = ["MBT", "MGC", "MES"]

    for inst_key in instruments:
        spec = INSTRUMENTS[inst_key]
        log.info("--- Training %s (%s) ---", inst_key, spec["name"])

        df_raw = pd.DataFrame()

        if inst_key == "MBT":
            try:
                log.info("[MBT] Fetching from Coinbase (1-min, ~14 days)...")
                all_rows = []
                end_ts   = int(__import__("time").time())
                gran     = 60
                for _ in range(MBT_COINBASE_TRAIN_PAGES):
                    url = (f"https://api.exchange.coinbase.com/products/BTC-USD/candles"
                           f"?granularity={gran}&end={end_ts}")
                    r   = requests.get(url, timeout=10)
                    page = r.json()
                    if not isinstance(page, list) or not page:
                        break
                    all_rows.extend(page)
                    end_ts = int(page[-1][0]) - gran
                    __import__("time").sleep(0.3)

                if all_rows:
                    all_rows = sorted(all_rows, key=lambda x: x[0])
                    rows = []
                    for c in all_rows:
                        try:
                            rows.append({
                                "timestamp": pd.Timestamp(int(c[0]), unit="s", tz="UTC"),
                                "open": float(c[3]), "high": float(c[2]),
                                "low": float(c[1]), "close": float(c[4]),
                                "volume": float(c[5]),
                            })
                        except Exception:
                            continue
                    df_raw = pd.DataFrame(rows).set_index("timestamp").astype(float)
                    df_raw = df_raw[~df_raw.index.duplicated(keep="last")]
                    df_raw = df_raw.dropna()
                    df_raw = df_raw[(df_raw["high"] - df_raw["low"]) > 0]
                    log.info("[MBT] Coinbase: %d bars fetched", len(df_raw))
            except Exception as e:
                log.warning("[MBT] Coinbase fetch failed: %s", e)

        if df_raw.empty:
            ticker  = spec["yahoo_ticker"]
            for interval, period in TRAINING_WINDOWS.get(
                    inst_key, [("5m", "60d"), ("1h", "730d")]):
                try:
                    use_interval, use_period, adjusted = normalize_yahoo_window(interval, period)
                    if adjusted:
                        log.info("[%s] Adjusting Yahoo window %s/%s -> %s/%s",
                                 inst_key, interval, period, use_interval, use_period)
                    log.info("[%s] Trying Yahoo %s %s...", inst_key, use_interval, use_period)
                    df_raw = fetch_yahoo_live(ticker, use_interval, use_period)
                    if len(df_raw) >= 200:
                        log.info("[%s] Got %d bars (%s %s)",
                                 inst_key, len(df_raw), use_interval, use_period)
                        break
                    df_raw = pd.DataFrame()
                except Exception as e:
                    log.warning("[%s] %s/%s failed: %s",
                                inst_key, use_interval, use_period, e)
                    df_raw = pd.DataFrame()

        min_train_bars = spec.get("min_train_bars", 100)
        if df_raw.empty or len(df_raw) < min_train_bars:
            log.error("[%s] Could not get enough training data (%d bars < %d) — skipping.",
                      inst_key, len(df_raw), min_train_bars)
            continue

        try:
            df = add_features(df_raw)
            df = add_labels_for(df, inst_key)
            long_pct = (df["label"] == 1).mean() * 100
            short_pct = (df["label"] == -1).mean() * 100
            flat_pct = (df["label"] == 0).mean() * 100
            log.info("[%s] Training on %d samples  long=%.1f%% short=%.1f%% flat=%.1f%%",
                     inst_key, len(df), long_pct, short_pct, flat_pct)
            pipe = train_model(df, spec["model_path"],
                               confidence_floor=spec.get("min_confidence", CFG["min_confidence"]))
            log.info("[%s] Done.", inst_key)
        except Exception as e:
            log.error("[%s] Training failed: %s", inst_key, e)

    log.info("=== TRAINING COMPLETE ===")

# ═══════════════════════════════════════════════════════════════════════════════
# ██  MAIN LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def run_loop(live: bool = False, instruments: list = None):
    mode = "LIVE" if live else "PAPER"
    log.info("=== %s MODE — Multi-Instrument Futures Bot ===", mode)

    if instruments is None:
        instruments = ["MBT", "MGC", "MES"]
    log.info("Instruments: %s", instruments)

    pipes = {}
    for inst_key in instruments:
        spec = INSTRUMENTS[inst_key]
        pipe = load_model(spec["model_path"])
        if pipe is None:
            log.info("[%s] No model — training now...", inst_key)
            run_train([inst_key])
            pipe = load_model(spec["model_path"])
        pipes[inst_key] = pipe

    engines = {k: PaperEngine(balance=10_000.0, inst_key=k) for k in instruments}

    last_train  = time.time()
    halted      = False
    last_day    = datetime.now(timezone.utc).date()
    loop_n      = 0

    log.info("Bot running. Ctrl+C to stop.\n")

    while True:
        t0     = time.time()
        loop_n += 1
        try:
            today = datetime.now(timezone.utc).date()
            if today != last_day:
                halted = False; last_day = today
                log.info("New day — reset.")
            for eng in engines.values():
                eng.reset_daily()

            if halted:
                log.info("Halted — daily loss limit.")
                _sleep_with_check(CFG["loop_seconds"], engines)
                continue

            if (time.time() - last_train) / 3600 >= CFG["retrain_hours"]:
                run_train(instruments)
                for k in instruments:
                    pipes[k] = load_model(INSTRUMENTS[k]["model_path"]) or pipes[k]
                last_train = time.time()

            for inst_key in instruments:
                spec   = INSTRUMENTS[inst_key]
                paper  = engines[inst_key]
                pipe   = pipes[inst_key]
                if pipe is None:
                    continue

                # Track signal/confidence at module scope for this instrument iteration
                signal     = None
                confidence = None

                try:
                    df  = add_features(fetch_instrument_candles(inst_key))
                    if df.empty or len(df) < 50:
                        log.warning("[%s] Not enough data.", inst_key)
                        continue
                    row = df.iloc[-1]
                    bal = paper.balance

                    log.info("[%s] Bar %d | %s | close=%.4f  ATR=%.4f  RSI=%.1f  bal=$%.2f",
                             inst_key, loop_n, df.index[-1].strftime("%H:%M UTC"),
                             row["close"], row["atr"], row["rsi"], bal)

                    # ── Capture position snapshot BEFORE update so we have the
                    #    direction even after position is cleared on close.
                    # FIX 3: Previously `signal` was referenced here before it
                    # was assigned (it's set via generate_signal further below),
                    # causing the wrong direction to be stored for the cooldown.
                    saved_position = {**paper.position} if paper.position else None

                    was_open = paper.position is not None
                    closed   = paper.update(row)

                    if closed and was_open and saved_position:
                        try:
                            import csv as _csv
                            with open(spec["log_file"], newline="") as _f:
                                last_t = list(_csv.DictReader(_f))[-1]
                            outcome = "win" if int(last_t.get("win",0)) else "loss"
                            update_trade_outcome(inst_key, outcome)
                            log.info("[%s] Trade outcome recorded: %s", inst_key, outcome.upper())

                            # FIX 3: Read direction from the closed trade record
                            # (saved_position or CSV), NOT from `signal` which is
                            # defined later in this loop and would be stale/wrong.
                            closed_direction = saved_position.get("direction")
                            closed_entry     = saved_position.get("entry")

                            if outcome == "loss":
                                setattr(paper, f"_last_loss_{inst_key}", closed_direction)
                                setattr(paper, f"_last_loss_bar_{inst_key}", loop_n)
                                # FIX 4: Also store the entry price of the losing trade
                                # so we can block re-entry at the same price level.
                                setattr(paper, f"_last_loss_entry_{inst_key}", closed_entry)

                            log_learning_event(inst_key, f"TRADE_{outcome.upper()}",
                                              f"{closed_direction} conf={saved_position.get('confidence',0):.3f}")

                            insights = analyze_losses(inst_key)
                            if insights.get("total_closed",0) % 5 == 0:
                                print_learning_summary(inst_key)

                            if outcome == "loss" and should_force_retrain(inst_key):
                                log.info("[%s] %d consecutive losses — forcing retrain!",
                                         inst_key, CONSEC_RETRAIN)
                                log_learning_event(inst_key, "FORCE_RETRAIN",
                                                  "Consecutive losses triggered retrain")
                                run_train([inst_key])
                                pipes[inst_key] = load_model(spec["model_path"]) or pipes[inst_key]
                                print_learning_summary(inst_key)
                        except Exception as _e:
                            log.warning("[%s] Could not record outcome: %s", inst_key, _e)

                    if paper.position:
                        log.info("[%s] Position open — waiting.", inst_key)
                        continue

                    if paper.daily_pnl_frac <= -CFG["daily_loss_limit"]:
                        log.warning("[%s] Daily loss limit hit.", inst_key)
                        halted = True
                        continue

                    ok, rmsg = regime_ok(df, inst_key)
                    log.info("[%s] Regime: %s", inst_key, rmsg)
                    if not ok:
                        continue

                    signal, confidence = generate_signal(pipe, df, inst_key)
                    if signal == "FLAT":
                        continue

                    spec_conf = spec.get("min_confidence", CFG["min_confidence"])
                    log.info("[%s] Conf: %.3f vs threshold %.3f",
                             inst_key, confidence, spec_conf)

                    if daily_loss_halt(inst_key):
                        log.info("[%s] Daily halt — too many losses today.", inst_key)
                        continue

                    feat_now = {k: float(row.get(k, 0)) for k in FEATURES}
                    blocked, sim_msg, sim_score = is_similar_to_recent_loss(
                        inst_key, feat_now, signal)
                    if sim_score > 0:
                        log.info("[%s] Loss memory: %.1f%% similar to past loss (last %dh)",
                                 inst_key, sim_score*100, LOSS_MEMORY_HOURS)
                    if blocked:
                        log.info("[%s] Skip — %.1f%% match to recent loss pattern",
                                 inst_key, sim_score*100)
                        continue

                    tok, tmsg = trend_ok(df, signal)
                    log.info("[%s] Trend: %s", inst_key, tmsg)
                    ema20n = float(row.get("ema20_norm", 0))
                    ema50n = float(row.get("ema50_norm", 0))
                    gap    = abs(ema20n - ema50n) * 100
                    if not tok and gap > 0.3:
                        continue

                    if inst_key == "MBT":
                        rate = fetch_funding_rate()
                        if signal == "LONG" and rate > CFG["funding_long_skip"]:
                            log.info("[%s] Funding skip: %+.4f%%", inst_key, rate*100)
                            continue
                        if signal == "SHORT" and rate < CFG["funding_short_skip"]:
                            log.info("[%s] Funding skip: %+.4f%%", inst_key, rate*100)
                            continue

                    params = compute_trade(bal, row["close"], row["atr"],
                                           inst_key, direction=signal)
                    if params is None:
                        continue

                    # ── FIX 3 & 4: Post-loss cooldown check ─────────────────
                    # Uses POST_LOSS_COOLDOWN_BARS (10) instead of 3, and guards
                    # against None direction. Also checks entry price proximity
                    # to prevent re-entering at the same level that just lost.
                    last_loss_dir   = getattr(paper, f"_last_loss_{inst_key}", None)
                    last_loss_bar   = getattr(paper, f"_last_loss_bar_{inst_key}", -99)
                    last_loss_entry = getattr(paper, f"_last_loss_entry_{inst_key}", None)
                    bars_since_this_loss = loop_n - last_loss_bar

                    if (last_loss_dir is not None
                            and last_loss_dir == signal
                            and bars_since_this_loss < POST_LOSS_COOLDOWN_BARS):
                        log.info("[%s] Post-loss cooldown: skip %s (%d bars remaining)",
                                 inst_key, signal,
                                 POST_LOSS_COOLDOWN_BARS - bars_since_this_loss)
                        continue

                    # FIX 4: Block re-entry within 0.15% of the last loss entry
                    # price for up to POST_LOSS_COOLDOWN_BARS bars. This prevents
                    # the bot from taking the same trade at the same price level
                    # that just stopped it out.
                    if (last_loss_entry is not None
                            and bars_since_this_loss < POST_LOSS_COOLDOWN_BARS):
                        price_diff_pct = abs(row["close"] - last_loss_entry) / (last_loss_entry + 1e-9) * 100
                        if price_diff_pct < 0.15:
                            log.info("[%s] Entry price %.4f within 0.15%% of last loss entry %.4f — skip",
                                     inst_key, row["close"], last_loss_entry)
                            continue

                    feat_snap = {k: float(row.get(k, 0)) for k in FEATURES}
                    save_trade_features(inst_key, feat_snap, signal, confidence)

                    paper.enter(params, confidence)

                except Exception as e:
                    log.error("[%s] Error: %s", inst_key, e)
                    continue

            if loop_n % 20 == 0:
                for k in instruments:
                    print_performance(k)

        except KeyboardInterrupt:
            log.info("Stopped by user.")
            break
        except Exception as e:
            log.exception("Main loop error: %s", e)
            time.sleep(30)

        _sleep_with_check(CFG["loop_seconds"], engines)

    for k in instruments:
        print_performance(k)

# ═══════════════════════════════════════════════════════════════════════════════
# ██  STATUS
# ═══════════════════════════════════════════════════════════════════════════════

def run_status(instruments: list = None):
    if instruments is None:
        instruments = list(INSTRUMENTS.keys())
    print("\n" + "="*60)
    print("  MULTI-FUTURES BOT — STATUS")
    print("="*60)
    for inst_key in instruments:
        spec  = INSTRUMENTS[inst_key]
        model = "found" if Path(spec["model_path"]).exists() else "MISSING"
        pos_f = Path(f"position_{inst_key}.json")
        pos   = json.load(open(pos_f)) if pos_f.exists() else None
        print(f"\n  [{inst_key}] {spec['name']}")
        print(f"  Model: {model}  Tick: ${spec['tick_value']}  Margin: ~${spec['init_margin']}")
        if pos:
            price = fetch_live_price(inst_key) or 0
            entry = float(pos.get("entry",0))
            contracts = int(pos.get("contracts", 1))
            pnl   = (price-entry)*spec["multiplier"]*contracts
            if pos.get("direction") == "SHORT":
                pnl = -pnl
            print(f"  OPEN {pos['direction']} x{contracts} @ {entry:.4f}  SL={pos['stop']}  TP={pos['take']}")
            print(f"  Live: {price:.4f}  Unrealised gross: ${pnl:+.2f}")
        else:
            print("  Position: FLAT")
        print_performance(inst_key)
    print("="*60)

# ═══════════════════════════════════════════════════════════════════════════════
# ██  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    setup_logging()
    print("""
  ╔══════════════════════════════════════════════════════════╗
  ║   MULTI-FUTURES ONE-TOUCH BOT                           ║
  ║   MBT (BTC) + MGC (Gold 10oz) + MES (S&P500 Micro)     ║
  ║   All CME products  |  Paper & Live via IB TWS          ║
  ╚══════════════════════════════════════════════════════════╝
    """)

    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--train",  action="store_true")
    g.add_argument("--paper",  action="store_true")
    g.add_argument("--live",   action="store_true")
    g.add_argument("--status", action="store_true")
    p.add_argument("--instrument", type=str, default=None,
                   help="Trade one instrument only: MBT, MGC, MES")
    args = p.parse_args()

    instruments = [args.instrument.upper()] if args.instrument else None

    if args.train:
        run_train(instruments)
    elif args.paper:
        run_loop(live=False, instruments=instruments)
    elif args.live:
        print("  WARNING: real money will be used.")
        if input("  Type CONFIRM: ").strip() != "CONFIRM":
            print("  Aborted.")
            return
        run_loop(live=True, instruments=instruments)
    elif args.status:
        run_status(instruments)


if __name__ == "__main__":
    main()
