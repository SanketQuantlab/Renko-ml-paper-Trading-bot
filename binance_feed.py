"""
binance_feed.py
===============
Binance REST (history / catch-up) and WebSocket (live closed candles) for the research bot.
Streams two intervals: 1m (regime filter) and the bot's timeframe (3m or 1h).
"""
import os
import json
import time
import logging
import threading
import requests
import pandas as pd
from websocket import WebSocketApp

logger = logging.getLogger("feed")

REST_BASE = os.getenv("BINANCE_REST", "https://api.binance.com")
WS_HOST = os.getenv("BINANCE_WS_HOST", "stream.binance.com:9443")
INTERVAL_MS = {"1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000, "1h": 3_600_000}
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "num_trades",
        "taker_buy_base_vol", "taker_buy_quote_vol", "ignore"]


def to_ns_utc(series):
    return pd.to_datetime(series, utc=True).astype("datetime64[ns, UTC]")


class RestFetcher:
    def __init__(self, symbol="BTCUSDT"):
        self.symbol = symbol.upper()

    def _get(self, interval, **params):
        p = {"symbol": self.symbol, "interval": interval, **params}
        for attempt in range(4):
            try:
                r = requests.get(f"{REST_BASE}/api/v3/klines", params=p, timeout=15)
                r.raise_for_status()
                return r.json()
            except Exception as e:
                logger.warning(f"REST klines error (attempt {attempt + 1}): {e}")
                time.sleep(2 * (attempt + 1))
        raise RuntimeError("Binance REST klines failed after retries")

    def range(self, interval, start_ms, end_ms=None):
        """Closed candles with open_time >= start_ms (paginated). Candles still open are dropped."""
        rows, cur = [], int(start_ms)
        while True:
            params = {"startTime": cur, "limit": 1000}
            if end_ms:
                params["endTime"] = int(end_ms)
            data = self._get(interval, **params)
            if not data:
                break
            rows.extend(data)
            if len(data) < 1000:
                break
            cur = data[-1][0] + 1
        now_ms = int(time.time() * 1000)
        rows = [r for r in rows if r[6] < now_ms]
        if not rows:
            return pd.DataFrame(columns=["open_time", "open", "high", "low", "close", "volume"])
        df = pd.DataFrame(rows, columns=COLS)
        df["open_time"] = to_ns_utc(pd.to_datetime(df["open_time"], unit="ms", utc=True))
        for c in ["open", "high", "low", "close", "volume"]:
            df[c] = df[c].astype(float)
        df = df.drop_duplicates("open_time").sort_values("open_time")
        return df[["open_time", "open", "high", "low", "close", "volume"]].reset_index(drop=True)

    def last(self, interval, n):
        now_ms = int(time.time() * 1000)
        start = now_ms - (n + 2) * INTERVAL_MS[interval]
        return self.range(interval, start).tail(n).reset_index(drop=True)


class BinanceFeed:
    """WebSocket with automatic reconnect, an on_connect hook (used to back-fill missed candles) and a stale-data watchdog."""

    def __init__(self, symbol, intervals, on_candle, on_connect=None, idle_limit=120):
        self.symbol = symbol.lower()
        self.intervals = intervals
        self.on_candle = on_candle
        self.on_connect = on_connect
        self.idle_limit = idle_limit
        self.ws = None
        self.running = False
        self.last_msg = time.time()

    def _url(self):
        streams = "/".join(f"{self.symbol}@kline_{i}" for i in self.intervals)
        return f"wss://{WS_HOST}/ws/{streams}"

    def _on_open(self, ws):
        logger.info("WebSocket connected")
        self.last_msg = time.time()
        if self.on_connect:
            try:
                self.on_connect()
            except Exception:
                logger.exception("on_connect (catch-up) failed")

    def _on_message(self, ws, message):
        self.last_msg = time.time()
        try:
            msg = json.loads(message)
            k = msg.get("k") if isinstance(msg, dict) else None
            if k and k.get("x"):
                self.on_candle({
                    "interval": k["i"],
                    "open_time": pd.Timestamp(int(k["t"]), unit="ms", tz="UTC"),
                    "open": float(k["o"]), "high": float(k["h"]), "low": float(k["l"]),
                    "close": float(k["c"]), "volume": float(k["v"]),
                })
        except Exception:
            logger.exception("error while handling candle message")

    def _on_error(self, ws, error):
        logger.error(f"WebSocket error: {error}")

    def _on_close(self, ws, code, msg):
        logger.warning(f"WebSocket closed: {code} {msg}")

    def _watchdog(self):
        while self.running:
            time.sleep(15)
            if self.ws is not None and time.time() - self.last_msg > self.idle_limit:
                logger.warning("No data received recently - forcing reconnect")
                try:
                    self.ws.close()
                except Exception:
                    pass
                self.last_msg = time.time()

    def run_forever(self):
        self.running = True
        threading.Thread(target=self._watchdog, daemon=True).start()
        while self.running:
            try:
                url = self._url()
                logger.info(f"Connecting to {url}")
                self.ws = WebSocketApp(url, on_open=self._on_open, on_message=self._on_message,
                                       on_error=self._on_error, on_close=self._on_close)
                self.ws.run_forever(ping_interval=30, ping_timeout=10)
            except Exception:
                logger.exception("WebSocket loop exception")
            if self.running:
                logger.info("Reconnecting in 5s ...")
                time.sleep(5)

    def stop(self):
        self.running = False
        if self.ws:
            self.ws.close()
