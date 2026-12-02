"""
strategy_core.py
================
Strategy logic for the research paper-trading bot.

generate_signals / compute_regime / engineer_features are copied verbatim from the live strategy.py
(and from the backtest notebook). map_regime_to_bricks differs by ONE thing: a stable sort, so bricks
formed in the same candle keep their true order (the notebook uses the same version).
Exit rules and P&L arithmetic are identical to the notebook's find_exit / net_pnl_from_prices.
"""
import numpy as np
import pandas as pd

# ---- parameters (same as the backtest notebook) ----
EMA_PERIOD = 34
CONSECUTIVE_BRICKS = 4
REGIME_EMA_PERIOD = 200
REGIME_ADX_PERIOD = 14
BRICK_USD = 100.0
MIN_BRICKS = 35
NOTIONAL = 10000.0            # fixed paper notional per trade (not compounded), as in the backtest
STOP_LOSS_PCT = 2.0
TAKE_PROFIT_PCT = 6.0
TRAILING_STOP_PCT = 3.0
FEE_PCT = 0.001

FEATURE_COLS = [
    "ema_dist_pct", "ema200_dist_pct", "consec_count", "dir_encoded", "momentum_3", "momentum_5",
    "momentum_10", "volatility_10", "adx_strength", "up_ratio_5", "up_ratio_10", "brick_return",
]


def generate_signals(renko_df: pd.DataFrame, ema_period: int = 34, consec_bricks: int = 4) -> pd.DataFrame:
    df = renko_df.copy()
    df["ema"] = df["close"].ewm(span=ema_period, adjust=False).mean()

    df["is_up"] = df["direction"] == "UP"
    df["consec"] = df["is_up"].groupby((df["is_up"] != df["is_up"].shift()).cumsum()).cumsum()

    df["signal"] = 0

    buy_cond = (
        (df["direction"] == "UP") &
        (df["close"] > df["ema"]) &
        (df["consec"] >= consec_bricks)
    )

    sell_cond = (df["direction"] == "DOWN") & (df["close"] < df["ema"])

    df.loc[buy_cond, "signal"] = 1
    df.loc[sell_cond, "signal"] = -1

    return df


def compute_regime(df_1m: pd.DataFrame, ema_period: int = 200, adx_period: int = 14) -> pd.DataFrame:
    df = df_1m.copy()
    df["ema200"] = df["close"].ewm(span=ema_period, adjust=False).mean()

    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(adx_period).mean()

    up_move = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)

    plus_di = 100 * (pd.Series(plus_dm).rolling(adx_period).mean() / atr)
    minus_di = 100 * (pd.Series(minus_dm).rolling(adx_period).mean() / atr)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["adx"] = dx.rolling(adx_period).mean().fillna(0)

    df["in_uptrend"] = df["close"] > df["ema200"]
    df["is_trending"] = df["adx"] >= 25.0

    return df


def map_regime_to_bricks(df_regime: pd.DataFrame, renko_df: pd.DataFrame) -> pd.DataFrame:
    df = renko_df.copy()
    # ONLY CHANGE vs live strategy.py: kind="stable" keeps same-candle bricks in their true order
    df_sorted = df.sort_values("timestamp", kind="stable")
    df_regime_sorted = df_regime[["open_time", "ema200", "adx", "in_uptrend", "is_trending"]].sort_values("open_time")

    df_merged = pd.merge_asof(
        df_sorted,
        df_regime_sorted,
        left_on="timestamp",
        right_on="open_time",
        direction="backward"
    )

    return df_merged.fillna({"in_uptrend": False, "is_trending": False, "adx": 0, "ema200": df_merged["close"]})


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    feat = df.copy()

    feat["ema_dist_pct"] = (feat["close"] - feat["ema"]) / feat["ema"] * 100.0
    feat["ema200_dist_pct"] = (feat["close"] - feat["ema200"]) / feat["ema200"] * 100.0
    feat["consec_count"] = feat["consec"]
    feat["dir_encoded"] = np.where(feat["direction"] == "UP", 1, -1)

    feat["momentum_3"] = feat["close"].pct_change(3).fillna(0)
    feat["momentum_5"] = feat["close"].pct_change(5).fillna(0)
    feat["momentum_10"] = feat["close"].pct_change(10).fillna(0)

    feat["volatility_10"] = feat["close"].rolling(10).std().fillna(0)
    feat["adx_strength"] = feat["adx"]

    feat["up_ratio_5"] = (feat["direction"] == "UP").rolling(5).mean().fillna(0)
    feat["up_ratio_10"] = (feat["direction"] == "UP").rolling(10).mean().fillna(0)
    feat["brick_return"] = (feat["close"] - feat["open"]) / feat["open"] * 100.0

    return feat


class RenkoState:
    """Same brick rules as the live LiveRenkoBuilder / the notebook. State = (last_top, last_bot)."""

    def __init__(self, brick_size=BRICK_USD):
        self.brick_size = brick_size
        self.last_top = None
        self.last_bot = None

    def restore(self, direction, brick_open, brick_close):
        if direction == "UP":
            self.last_top, self.last_bot = brick_close, brick_open
        else:
            self.last_bot, self.last_top = brick_close, brick_open

    def update(self, price, ts, next_num):
        """Returns the list of new bricks formed by this price (possibly empty)."""
        if self.last_top is None:
            self.last_top = price
            self.last_bot = price
            return []
        out = []
        bs = self.brick_size
        while price >= self.last_top + bs:
            o, c = self.last_top, self.last_top + bs
            out.append({"brick_num": next_num + len(out), "open": o, "close": c, "direction": "UP", "timestamp": ts})
            self.last_top, self.last_bot = c, o
        while price <= self.last_bot - bs:
            o, c = self.last_bot, self.last_bot - bs
            out.append({"brick_num": next_num + len(out), "open": o, "close": c, "direction": "DOWN", "timestamp": ts})
            self.last_bot, self.last_top = c, o
        return out


def evaluate_exit(price, entry_price, peak, raw_signal):
    """Exit rules in the same order as paper_trading.py / the notebook. Returns (new_peak, reason or None)."""
    if price > peak:
        peak = price
    pnl_pct = (price - entry_price) / entry_price * 100.0
    trailing = peak * (1.0 - TRAILING_STOP_PCT / 100.0)
    if price <= trailing and peak >= entry_price:
        return peak, "TRAILING_STOP"
    if pnl_pct <= -STOP_LOSS_PCT:
        return peak, "STOP_LOSS"
    if pnl_pct >= TAKE_PROFIT_PCT:
        return peak, "TAKE_PROFIT"
    if raw_signal == -1:
        return peak, "STRATEGY_SELL"
    return peak, None


def trade_net_pnl(entry_price, exit_price):
    """Fee on entry and exit, fixed notional - identical to the notebook's net_pnl_from_prices."""
    return NOTIONAL * ((1.0 - FEE_PCT) ** 2 * (exit_price / entry_price) - 1.0)
