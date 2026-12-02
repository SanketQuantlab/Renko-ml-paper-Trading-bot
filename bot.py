"""
bot.py - research paper-trading bot (one process per timeframe)
================================================================
    python bot.py --tf 3m         # live paper trading on 3-minute bricks   -> database research_3m
    python bot.py --tf 1h         # live paper trading on 1-hour bricks     -> database research_1h
    python bot.py --tf 3m --check # connectivity / model / database self-test, then exit

Each bot runs seven independent paper traders on the SAME signals:
    NO_ML (every signal); XGB_055/060/065 (taken only if the XGBoost win-probability >= threshold);
    RF_055/060/065 (same, using the Random Forest model).
Strategy and exit rules are those of the backtest (see strategy_core.py).
"""
import os
import sys
import json
import time
import uuid
import pickle
import logging
import argparse
import traceback
from logging.handlers import RotatingFileHandler

import numpy as np
import pandas as pd

from strategy_core import (EMA_PERIOD, CONSECUTIVE_BRICKS, REGIME_EMA_PERIOD, REGIME_ADX_PERIOD, BRICK_USD, MIN_BRICKS,
                           NOTIONAL, STOP_LOSS_PCT, TAKE_PROFIT_PCT, TRAILING_STOP_PCT, FEE_PCT, FEATURE_COLS,
                           generate_signals, compute_regime, map_regime_to_bricks, engineer_features,
                           RenkoState, evaluate_exit, trade_net_pnl)

CODE_VERSION = "research-bot-1.1"
# variant -> (model, threshold). NO_ML takes every signal that passes the technical + regime filters.
VARIANTS = {"NO_ML": (None, None),
            "XGB_055": ("XGB", 0.55), "XGB_060": ("XGB", 0.60), "XGB_065": ("XGB", 0.65),
            "RF_055": ("RF", 0.55), "RF_060": ("RF", 0.60), "RF_065": ("RF", 0.65)}
TF_MINUTES = {"1m": 1, "3m": 3, "1h": 60}
WARMUP_TF_CANDLES = 1000
M1_WINDOW = 1500
BRICK_WINDOW = 3000

logger = logging.getLogger("bot")


def to_ns_utc(series):
    return pd.to_datetime(series, utc=True).astype("datetime64[ns, UTC]")


class ResearchBot:
    def __init__(self, tf, store, models, brick_window=BRICK_WINDOW, m1_window=M1_WINDOW):
        self.tf = tf
        self.store = store
        self.models = models          # {"XGB": (model, scaler), "RF": (model, scaler)}
        self.variants = {v: mt for v, mt in VARIANTS.items() if mt[0] is None or mt[0] in models}
        self.brick_window = brick_window
        self.m1_window = m1_window
        self.renko = RenkoState(BRICK_USD)
        self.bricks = []
        self.next_brick_num = 0
        self.m1 = pd.DataFrame({"open_time": pd.Series(dtype="datetime64[ns, UTC]"), "open": [], "high": [], "low": [], "close": [], "volume": []})
        self.last_tf_ts = None
        self.pos = {v: self._flat() for v in self.variants}
        self.cache = None
        self.ignore_until_brick = -1
        self.fetcher = None

    @staticmethod
    def _flat():
        return {"status": "FLAT", "entry_time": None, "entry_price": None, "peak": None, "signal_id": None, "ml_prob": None}

    def _beat(self, status):
        try:
            self.store.heartbeat(f"bot_{self.tf}", self.last_tf_ts, status)
        except Exception:
            logger.exception("heartbeat failed")

    # ------------------------------------------------------------------ startup
    def startup(self, fetcher):
        self.fetcher = fetcher
        rows = self.store.load_bricks(self.brick_window)
        fresh = not rows
        if not fresh:
            self.bricks = rows
            self.next_brick_num = rows[-1]["brick_num"] + 1
            self.renko.restore(rows[-1]["direction"], rows[-1]["open"], rows[-1]["close"])
            self.last_tf_ts = self.store.last_candle_time(self.tf)
            for v, p in self.store.load_positions().items():
                if v in self.pos and p["status"] == "OPEN":
                    mk = self.variants[v][0]
                    prob = self.store.get_signal_prob(p["signal_id"], mk) if (p["signal_id"] and mk) else None
                    self.pos[v] = {"status": "OPEN", "entry_time": p["entry_time"], "entry_price": p["entry_price"],
                                   "peak": p["peak"], "signal_id": p["signal_id"], "ml_prob": prob}
                    logger.info(f"Restored OPEN position {v}: entry {p['entry_price']} at {p['entry_time']}")
            logger.info(f"Restored {len(rows)} bricks, last candle {self.last_tf_ts}")
        self._load_1m_history(fresh)
        if fresh:
            tf_df = fetcher.last(self.tf, WARMUP_TF_CANDLES)
            logger.info(f"Fresh start: warming up on {len(tf_df)} {self.tf} candles (no trading during warm-up)")
            self.store.save_candles_bulk(self.tf, tf_df)
            for r in tf_df.itertuples():
                self.on_tf_candle({"open_time": r.open_time, "open": r.open, "high": r.high, "low": r.low,
                                   "close": r.close, "volume": r.volume}, trading=False, persist_candle=False)
            self.ignore_until_brick = self.next_brick_num - 1
            logger.info(f"Warm-up done: {self.next_brick_num} bricks. Signals on bricks up to #{self.ignore_until_brick} are ignored.")
        self.catch_up()

    def _load_1m_history(self, fresh):
        now = pd.Timestamp.now(tz="UTC")
        start = now - pd.Timedelta(minutes=M1_WINDOW)
        if not fresh and self.last_tf_ts is not None:
            start = min(start, self.last_tf_ts - pd.Timedelta(minutes=300))
        start = max(start, now - pd.Timedelta(minutes=6000))
        df = self.fetcher.range("1m", int(start.timestamp() * 1000))
        if len(df):
            self.store.save_candles_bulk("1m", df)
            self.m1 = df.tail(self.m1_window).reset_index(drop=True)
        logger.info(f"Loaded {len(df)} one-minute candles for the regime filter")

    def catch_up(self):
        """Process any closed timeframe candles we have not seen yet (restart / reconnect gaps)."""
        if self.fetcher is None or self.last_tf_ts is None:
            return
        step = pd.Timedelta(minutes=TF_MINUTES[self.tf])
        start = self.last_tf_ts + step
        df = self.fetcher.range(self.tf, int(start.timestamp() * 1000))
        if len(df) == 0:
            return
        # make sure the regime filter has the 1m candles covering the gap
        m1_need = self.fetcher.range("1m", int((start - pd.Timedelta(minutes=300)).timestamp() * 1000))
        if len(m1_need):
            self.store.save_candles_bulk("1m", m1_need)
            merged = pd.concat([self.m1, m1_need]).drop_duplicates("open_time").sort_values("open_time")
            self.m1 = merged.tail(max(self.m1_window, len(m1_need))).reset_index(drop=True)
        self._beat("CATCHUP")
        logger.info(f"Catching up on {len(df)} missed {self.tf} candle(s)")
        for r in df.itertuples():
            self.on_tf_candle({"open_time": r.open_time, "open": r.open, "high": r.high, "low": r.low,
                               "close": r.close, "volume": r.volume}, trading=True)

    # ------------------------------------------------------------------ live candle handlers
    def on_candle(self, c):
        try:
            if c["interval"] == "1m":
                self.on_1m_candle(c)
            elif c["interval"] == self.tf:
                self.on_tf_candle(c, trading=True)
        except Exception:
            logger.error("Error while processing candle:\n" + traceback.format_exc())

    def on_1m_candle(self, c):
        ts = pd.Timestamp(c["open_time"])
        if len(self.m1) and ts <= self.m1["open_time"].iloc[-1]:
            return
        row = pd.DataFrame([{"open_time": ts, "open": c["open"], "high": c["high"], "low": c["low"], "close": c["close"], "volume": c["volume"]}])
        row["open_time"] = to_ns_utc(row["open_time"])
        self.m1 = pd.concat([self.m1, row]).tail(self.m1_window).reset_index(drop=True)
        self.store.save_candle("1m", c)
        self._beat("RUNNING")

    def on_tf_candle(self, c, trading=True, persist_candle=True):
        ts = pd.Timestamp(c["open_time"])
        if self.last_tf_ts is not None and ts <= self.last_tf_ts:
            return
        self.last_tf_ts = ts
        price = float(c["close"])
        if persist_candle:
            self.store.save_candle(self.tf, c)

        new = self.renko.update(price, ts, self.next_brick_num)
        if new:
            self.next_brick_num += len(new)
            self.bricks.extend(new)
            self.bricks = self.bricks[-self.brick_window:]
            self.store.save_bricks(new)
            logger.info(f"NEW RENKO BRICK(S): {', '.join(b['direction'] + ' ' + format(b['open'], '.2f') + '->' + format(b['close'], '.2f') for b in new)}")
        if not trading:
            return
        if self.next_brick_num < MIN_BRICKS:
            self._beat("WAITING_FOR_BRICKS")
            return

        df = pd.DataFrame(self.bricks)
        df["timestamp"] = to_ns_utc(df["timestamp"])
        sig_df = generate_signals(df, ema_period=EMA_PERIOD, consec_bricks=CONSECUTIVE_BRICKS)
        last = sig_df.iloc[-1]
        raw = int(last["signal"])
        latest_num = int(last["brick_num"])

        for v in self.variants:                 # 1) exits (same order as the live loop)
            self._check_exit(v, ts, price, raw)
        if raw == 1 and latest_num > self.ignore_until_brick:   # 2) entries
            self._handle_buy(sig_df, latest_num, ts, price)
        self._mark_positions(price)
        logger.info(f"{self.tf} CANDLE {ts} close={price:.2f} | signal={raw} | open: "
                    + ",".join(v for v, p in self.pos.items() if p["status"] == "OPEN"))
        self._beat("RUNNING")

    # ------------------------------------------------------------------ trading logic
    def _handle_buy(self, sig_df, latest_num, ts, price):
        info = self.cache
        if info is None or info["brick_num"] != latest_num:
            reg = compute_regime(self.m1.reset_index(drop=True), REGIME_EMA_PERIOD, REGIME_ADX_PERIOD)
            mapped = map_regime_to_bricks(reg, sig_df)
            row = engineer_features(mapped).iloc[-1]
            in_up, trending = bool(row["in_uptrend"]), bool(row["is_trending"])
            regime_pass = in_up and trending
            feats = {c: float(row[c]) for c in FEATURE_COLS}
            probs = {}
            if regime_pass:
                X = np.array([[row[c] for c in FEATURE_COLS]], dtype=np.float32)
                for key, (m, sc) in self.models.items():
                    probs[key] = float(m.predict_proba(sc.transform(X))[0, 1])
            sid, decisions = self.store.upsert_signal({
                "candle_time": ts, "brick_num": latest_num, "price": price, "in_uptrend": in_up, "is_trending": trending,
                "regime_pass": regime_pass, "features": feats, "probs": probs})
            info = {"brick_num": latest_num, "signal_id": sid, "regime_pass": regime_pass, "probs": probs, "decisions": decisions}
            self.cache = info
            logger.info(f"BUY SIGNAL brick #{latest_num}: regime_pass={regime_pass} (uptrend={in_up}, trending={trending}) "
                        f"probabilities={ {k: round(x, 4) for k, x in probs.items()} }")

        for v, (mk, thr) in self.variants.items():
            p = self.pos[v]
            prior = info["decisions"].get(v)
            if p["status"] == "OPEN":
                if prior is None:
                    self._set_decision(info, v, "SKIP_IN_POSITION")
                continue
            if not info["regime_pass"]:
                d = "BLOCKED_REGIME"
            elif mk is not None and info["probs"].get(mk, 0.0) < thr:
                d = "SKIP_PROB"
            else:
                d = "ENTERED"
            if d == "ENTERED":
                self._enter(v, ts, price, info, info["probs"].get(mk) if mk else None)
                self._set_decision(info, v, "ENTERED")
            elif prior != "ENTERED":
                self._set_decision(info, v, d)

    def _set_decision(self, info, v, d):
        if info["decisions"].get(v) != d:
            info["decisions"][v] = d
            self.store.update_decision(info["signal_id"], v, d)

    def _enter(self, v, ts, price, info, prob):
        self.pos[v] = {"status": "OPEN", "entry_time": ts, "entry_price": price, "peak": price,
                       "signal_id": info["signal_id"], "ml_prob": prob}
        self.store.save_position(v, self.pos[v])
        logger.info(f"PAPER ENTRY [{v}] @ {price:.2f} (probability {prob})")

    def _check_exit(self, v, ts, price, raw):
        p = self.pos[v]
        if p["status"] != "OPEN":
            return
        p["peak"], reason = evaluate_exit(price, p["entry_price"], p["peak"], raw)
        if reason is None:
            return
        net = trade_net_pnl(p["entry_price"], price)
        trade = {"trade_id": str(uuid.uuid4()), "signal_id": p["signal_id"], "entry_time": p["entry_time"], "exit_time": ts,
                 "entry_price": p["entry_price"], "exit_price": price, "net_pnl": net, "pnl_pct": net / NOTIONAL * 100.0,
                 "exit_reason": reason, "holding_minutes": (ts - p["entry_time"]).total_seconds() / 60.0,
                 "ml_probability": p["ml_prob"]}
        self.store.save_trade(v, trade)
        self.store.clear_position(v)
        self.pos[v] = self._flat()
        logger.info(f"PAPER EXIT [{v}] {reason} @ {price:.2f}  net P&L ${net:.2f} ({trade['pnl_pct']:.2f}%)")

    def _mark_positions(self, price):
        for v, p in self.pos.items():
            if p["status"] == "OPEN":
                try:
                    self.store.mark_position(v, p["peak"], price, (price - p["entry_price"]) / p["entry_price"] * 100.0)
                except Exception:
                    logger.exception("mark_position failed")


# ---------------------------------------------------------------------- main / self-test
def setup_logging(tf):
    base = os.path.dirname(os.path.abspath(__file__))
    log_dir = os.path.join(os.path.dirname(base), "logs")
    os.makedirs(log_dir, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fh = RotatingFileHandler(os.path.join(log_dir, f"bot_{tf}.log"), maxBytes=20_000_000, backupCount=5)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)
    return log_dir


def load_models(tf):
    """Both models are required: the research design compares XGBoost and Random Forest on identical signals."""
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models, paths = {}, []
    for key, prefix in (("XGB", "xgb"), ("RF", "rf")):
        path = os.path.join(base, "models", f"{prefix}_{tf}_live.pkl")
        with open(path, "rb") as f:
            d = pickle.load(f)
        if not hasattr(d["model"], "predict_proba"):
            raise ValueError(f"{path}: model has no predict_proba")
        models[key] = (d["model"], d["scaler"])
        paths.append(os.path.basename(path))
    return models, ", ".join(paths)


def make_store(tf, log_dir):
    from db_store import MySQLStore
    return MySQLStore(os.getenv("DB_HOST", "127.0.0.1"), os.getenv("DB_PORT", "3306"), os.getenv("DB_USER", "research_user"),
                      os.getenv("DB_PASSWORD", ""), f"research_{tf}", fallback_dir=log_dir)


def run_check(tf):
    from binance_feed import RestFetcher, BinanceFeed
    ok = True
    print(f"--- self-test for {tf} ---")
    try:
        models, paths = load_models(tf)
        for key, (m, sc) in models.items():
            p = m.predict_proba(sc.transform(np.zeros((1, len(FEATURE_COLS)), dtype=np.float32)))[0, 1]
            print(f"[OK] {key} model loaded (probability for an all-zero input = {p:.3f})")
    except Exception as e:
        ok = False; print(f"[FAIL] models: {e}")
    try:
        from db_store import VARIANT_TABLE
        store = make_store(tf, ".")
        rows, _ = store._exec("SHOW TABLES", fetch=True)
        names = {list(r.values())[0] for r in rows}
        missing = [t for t in list(VARIANT_TABLE.values()) + ["signals", "positions", "candles", "bricks", "heartbeat", "bot_runs"] if t not in names]
        cols, _ = store._exec("SHOW COLUMNS FROM signals", fetch=True)
        colnames = {c["Field"] for c in cols}
        need = {"rf_probability", "dec_rf_055", "dec_rf_060", "dec_rf_065"}
        if missing or not need <= colnames:
            ok = False; print(f"[FAIL] database research_{tf} is missing: tables {missing}, columns {sorted(need - colnames)} -> run setup_database.sh")
        else:
            print(f"[OK] database research_{tf}: schema complete ({len(names)} tables)")
    except Exception as e:
        ok = False; print(f"[FAIL] database: {e}")
    try:
        f = RestFetcher(os.getenv("SYMBOL", "BTCUSDT"))
        df = f.last(tf, 3)
        print(f"[OK] Binance REST: last {tf} candle {df['open_time'].iloc[-1]} close {df['close'].iloc[-1]}")
    except Exception as e:
        ok = False; print(f"[FAIL] Binance REST: {e}")
    try:
        got = []
        feed = BinanceFeed(os.getenv("SYMBOL", "BTCUSDT"), ["1m"], lambda c: None)
        import websocket
        ws = websocket.create_connection(feed._url(), timeout=15)
        msg = ws.recv(); ws.close()
        print(f"[OK] Binance WebSocket: received a message ({len(msg)} bytes)")
    except Exception as e:
        ok = False; print(f"[FAIL] Binance WebSocket: {e}")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", required=True, choices=["3m", "1h"])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
    except Exception:
        pass
    if args.check:
        sys.exit(0 if run_check(args.tf) else 1)

    from binance_feed import RestFetcher, BinanceFeed
    log_dir = setup_logging(args.tf)
    models, model_files = load_models(args.tf)
    store = make_store(args.tf, log_dir)
    store.init_run(args.tf, model_files, {
        "brick_usd": BRICK_USD, "ema": EMA_PERIOD, "consec": CONSECUTIVE_BRICKS, "sl": STOP_LOSS_PCT, "tp": TAKE_PROFIT_PCT,
        "tsl": TRAILING_STOP_PCT, "fee": FEE_PCT, "notional": NOTIONAL, "variants": VARIANTS}, CODE_VERSION)
    bot = ResearchBot(args.tf, store, models)
    symbol = os.getenv("SYMBOL", "BTCUSDT")
    bot.startup(RestFetcher(symbol))
    feed = BinanceFeed(symbol, ["1m", args.tf], bot.on_candle, on_connect=bot.catch_up)
    logger.info(f"Research bot {CODE_VERSION} running: timeframe {args.tf}, database research_{args.tf}")
    try:
        feed.run_forever()
    except KeyboardInterrupt:
        feed.stop()


if __name__ == "__main__":
    main()
