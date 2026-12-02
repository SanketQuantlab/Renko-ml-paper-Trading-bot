"""
db_store.py
===========
Storage layer. MySQLStore writes to the research_3m / research_1h databases (one bot per database).
MemoryStore has the same interface and is used for testing.
All timestamps are stored as naive UTC DATETIME.
"""
import json
import time
import logging
import os
import math
import pandas as pd

logger = logging.getLogger("db")

VARIANT_TABLE = {"NO_ML": "trades_noml",
                 "XGB_055": "trades_xgb_055", "XGB_060": "trades_xgb_060", "XGB_065": "trades_xgb_065",
                 "RF_055": "trades_rf_055", "RF_060": "trades_rf_060", "RF_065": "trades_rf_065"}
VARIANT_DEC_COL = {"NO_ML": "dec_noml",
                   "XGB_055": "dec_xgb_055", "XGB_060": "dec_xgb_060", "XGB_065": "dec_xgb_065",
                   "RF_055": "dec_rf_055", "RF_060": "dec_rf_060", "RF_065": "dec_rf_065"}
PROB_COL = {"XGB": "xgb_probability", "RF": "rf_probability"}
FEATURES = ["ema_dist_pct", "ema200_dist_pct", "consec_count", "dir_encoded", "momentum_3", "momentum_5",
            "momentum_10", "volatility_10", "adx_strength", "up_ratio_5", "up_ratio_10", "brick_return"]


def _dt(ts):
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.tz_localize(None).to_pydatetime()


def _ts(dt):
    return None if dt is None else pd.Timestamp(dt, tz="UTC")


def _f(x):
    if x is None:
        return None
    try:
        x = float(x)
    except Exception:
        return None
    return None if (math.isnan(x) or math.isinf(x)) else x


class MySQLStore:
    def __init__(self, host, port, user, password, database, fallback_dir="."):
        self.cfg = dict(host=host, port=int(port), user=user, password=password, database=database, autocommit=True)
        self.database = database
        self.conn = None
        self.fallback = os.path.join(fallback_dir, f"unsaved_{database}.jsonl")

    # ---------- connection helpers ----------
    def _connect(self):
        import mysql.connector
        self.conn = mysql.connector.connect(**self.cfg)

    def _exec(self, sql, params=None, many=False, fetch=False):
        import mysql.connector
        last = None
        for attempt in range(4):
            try:
                if self.conn is None or not self.conn.is_connected():
                    self._connect()
                cur = self.conn.cursor(dictionary=True) if fetch else self.conn.cursor()
                if many:
                    cur.executemany(sql, params)
                else:
                    cur.execute(sql, params or ())
                rows = cur.fetchall() if fetch else None
                lid = cur.lastrowid
                cur.close()
                return rows, lid
            except mysql.connector.Error as e:
                last = e
                logger.warning(f"MySQL error (attempt {attempt + 1}): {e}")
                self.conn = None
                time.sleep(2 * (attempt + 1))
        raise last

    # ---------- run / heartbeat ----------
    def init_run(self, timeframe, model_file, config, code_version):
        self._exec("INSERT INTO bot_runs (timeframe, started_at, model_file, config_json, code_version) VALUES (%s,%s,%s,%s,%s)",
                   (timeframe, _dt(pd.Timestamp.now(tz="UTC")), model_file, json.dumps(config), code_version))

    def heartbeat(self, name, last_candle_time, status):
        self._exec("INSERT INTO heartbeat (bot_name,last_candle_time,last_seen_at,status) VALUES (%s,%s,%s,%s) "
                   "ON DUPLICATE KEY UPDATE last_candle_time=VALUES(last_candle_time), last_seen_at=VALUES(last_seen_at), status=VALUES(status)",
                   (name, _dt(last_candle_time) if last_candle_time is not None else None, _dt(pd.Timestamp.now(tz="UTC")), status))

    # ---------- candles / bricks ----------
    def save_candle(self, tf, c):
        self._exec("INSERT IGNORE INTO candles (timeframe,open_time,open_price,high_price,low_price,close_price,volume) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                   (tf, _dt(c["open_time"]), c["open"], c["high"], c["low"], c["close"], c["volume"]))

    def save_candles_bulk(self, tf, df):
        if df is None or len(df) == 0:
            return
        rows = [(tf, _dt(r.open_time), r.open, r.high, r.low, r.close, r.volume) for r in df.itertuples()]
        self._exec("INSERT IGNORE INTO candles (timeframe,open_time,open_price,high_price,low_price,close_price,volume) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                   rows, many=True)

    def last_candle_time(self, tf):
        rows, _ = self._exec("SELECT MAX(open_time) AS t FROM candles WHERE timeframe=%s", (tf,), fetch=True)
        return _ts(rows[0]["t"]) if rows and rows[0]["t"] is not None else None

    def save_bricks(self, bricks):
        if not bricks:
            return
        rows = [(b["brick_num"], _dt(b["timestamp"]), b["direction"], b["open"], b["close"]) for b in bricks]
        self._exec("INSERT IGNORE INTO bricks (brick_num,candle_time,direction,open_price,close_price) VALUES (%s,%s,%s,%s,%s)",
                   rows, many=True)

    def load_bricks(self, limit):
        rows, _ = self._exec("SELECT brick_num,candle_time,direction,open_price,close_price FROM bricks ORDER BY brick_num DESC LIMIT %s",
                             (int(limit),), fetch=True)
        out = [{"brick_num": r["brick_num"], "timestamp": _ts(r["candle_time"]), "direction": r["direction"],
                "open": r["open_price"], "close": r["close_price"]} for r in rows]
        return out[::-1]

    # ---------- signals ----------
    def upsert_signal(self, s):
        cols = ["candle_time", "brick_num", "price", "in_uptrend", "is_trending", "regime_pass"] + FEATURES + ["xgb_probability", "rf_probability"]
        vals = [_dt(s["candle_time"]), s["brick_num"], s["price"], int(s["in_uptrend"]), int(s["is_trending"]), int(s["regime_pass"])] \
               + [_f(s["features"][c]) for c in FEATURES] + [_f(s["probs"].get("XGB")), _f(s["probs"].get("RF"))]
        sql = (f"INSERT INTO signals ({','.join(cols)}) VALUES ({','.join(['%s'] * len(cols))}) "
               "ON DUPLICATE KEY UPDATE signal_id=LAST_INSERT_ID(signal_id)")
        _, sid = self._exec(sql, vals)
        rows, _ = self._exec(f"SELECT {','.join(VARIANT_DEC_COL.values())} FROM signals WHERE signal_id=%s", (sid,), fetch=True)
        dec = {}
        for v, col in VARIANT_DEC_COL.items():
            if rows and rows[0][col] is not None:
                dec[v] = rows[0][col]
        return sid, dec

    def update_decision(self, signal_id, variant, decision):
        col = VARIANT_DEC_COL[variant]
        self._exec(f"UPDATE signals SET {col}=%s WHERE signal_id=%s", (decision, signal_id))

    def get_signal_prob(self, signal_id, model="XGB"):
        col = PROB_COL[model]
        rows, _ = self._exec(f"SELECT {col} AS p FROM signals WHERE signal_id=%s", (signal_id,), fetch=True)
        return rows[0]["p"] if rows else None

    # ---------- positions / trades ----------
    def load_positions(self):
        rows, _ = self._exec("SELECT * FROM positions", fetch=True)
        out = {}
        for r in rows:
            out[r["variant"]] = {"status": r["status"], "signal_id": r["signal_id"], "entry_time": _ts(r["entry_time"]),
                                 "entry_price": r["entry_price"], "peak": r["peak_price"]}
        return out

    def save_position(self, variant, pos):
        self._exec("INSERT INTO positions (variant,status,signal_id,entry_time,entry_price,peak_price,last_price,unrealized_pnl_pct,updated_at) "
                   "VALUES (%s,'OPEN',%s,%s,%s,%s,%s,0,%s) ON DUPLICATE KEY UPDATE status='OPEN',signal_id=VALUES(signal_id),"
                   "entry_time=VALUES(entry_time),entry_price=VALUES(entry_price),peak_price=VALUES(peak_price),"
                   "last_price=VALUES(last_price),unrealized_pnl_pct=0,updated_at=VALUES(updated_at)",
                   (variant, pos["signal_id"], _dt(pos["entry_time"]), pos["entry_price"], pos["peak"], pos["entry_price"],
                    _dt(pd.Timestamp.now(tz="UTC"))))

    def mark_position(self, variant, peak, last_price, unrealized):
        self._exec("UPDATE positions SET peak_price=%s,last_price=%s,unrealized_pnl_pct=%s,updated_at=%s WHERE variant=%s AND status='OPEN'",
                   (peak, last_price, unrealized, _dt(pd.Timestamp.now(tz="UTC")), variant))

    def clear_position(self, variant):
        self._exec("INSERT INTO positions (variant,status,updated_at) VALUES (%s,'FLAT',%s) ON DUPLICATE KEY UPDATE status='FLAT',signal_id=NULL,"
                   "entry_time=NULL,entry_price=NULL,peak_price=NULL,last_price=NULL,unrealized_pnl_pct=NULL,updated_at=VALUES(updated_at)",
                   (variant, _dt(pd.Timestamp.now(tz="UTC"))))

    def save_trade(self, variant, t):
        table = VARIANT_TABLE[variant]
        params = (t["trade_id"], t["signal_id"], _dt(t["entry_time"]), _dt(t["exit_time"]), t["entry_price"], t["exit_price"],
                  t["net_pnl"], t["pnl_pct"], t["exit_reason"], t["holding_minutes"], _f(t["ml_probability"]))
        try:
            self._exec(f"INSERT INTO {table} (trade_id,signal_id,entry_time,exit_time,entry_price,exit_price,net_pnl,pnl_pct,exit_reason,holding_minutes,ml_probability) "
                       "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)", params)
        except Exception:
            logger.exception("TRADE SAVE FAILED - writing to local fallback file")
            with open(self.fallback, "a") as f:
                f.write(json.dumps({"variant": variant, "trade": {k: str(v) for k, v in t.items()}}) + "\n")


class MemoryStore:
    """Same interface, kept in memory (used by the tests)."""

    def __init__(self):
        self.candles = {}
        self.bricks = []
        self.signals = {}
        self.sig_key = {}
        self.positions = {v: {"status": "FLAT"} for v in VARIANT_TABLE}
        self.trades = {v: [] for v in VARIANT_TABLE}
        self.beats = []

    def init_run(self, *a, **k): pass
    def heartbeat(self, name, last_candle_time, status): self.beats.append((name, last_candle_time, status))
    def save_candle(self, tf, c): self.candles.setdefault(tf, {})[pd.Timestamp(c["open_time"])] = dict(c)

    def save_candles_bulk(self, tf, df):
        for r in df.itertuples():
            self.candles.setdefault(tf, {})[pd.Timestamp(r.open_time)] = {"open_time": r.open_time, "close": r.close}

    def last_candle_time(self, tf):
        d = self.candles.get(tf)
        return max(d) if d else None

    def save_bricks(self, bricks):
        have = {b["brick_num"] for b in self.bricks}
        self.bricks += [dict(b) for b in bricks if b["brick_num"] not in have]

    def load_bricks(self, limit): return [dict(b) for b in sorted(self.bricks, key=lambda b: b["brick_num"])[-limit:]]

    def upsert_signal(self, s):
        key = (pd.Timestamp(s["candle_time"]), s["brick_num"])
        if key in self.sig_key:
            sid = self.sig_key[key]
            return sid, dict(self.signals[sid]["dec"])
        sid = len(self.signals) + 1
        self.sig_key[key] = sid
        self.signals[sid] = {**s, "dec": {}}
        return sid, {}

    def update_decision(self, sid, variant, decision): self.signals[sid]["dec"][variant] = decision
    def get_signal_prob(self, sid, model="XGB"): return self.signals[sid]["probs"].get(model) if sid in self.signals else None
    def load_positions(self): return {v: dict(p) for v, p in self.positions.items()}
    def save_position(self, v, pos): self.positions[v] = {"status": "OPEN", "signal_id": pos["signal_id"], "entry_time": pos["entry_time"],
                                                          "entry_price": pos["entry_price"], "peak": pos["peak"]}
    def mark_position(self, v, peak, last_price, unrealized):
        if self.positions[v]["status"] == "OPEN":
            self.positions[v]["peak"] = peak
    def clear_position(self, v): self.positions[v] = {"status": "FLAT"}
    def save_trade(self, v, t): self.trades[v].append(dict(t))
