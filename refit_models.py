"""
refit_models.py
===============
Builds the models used by the live research bot.

Reads  ../data/candidates_3m.csv  and  ../data/candidates_1h.csv  (written by the backtest notebook: every historical signal
with its 12 features and win/loss outcome) and fits, per timeframe, an XGBoost model AND a Random Forest model on ALL of those
signals (2019-2025). Writes ../models/xgb_<tf>_live.pkl and ../models/rf_<tf>_live.pkl  ({"model", "scaler", "meta"}).

Why refit on everything: the backtest validated the method on a 2023-2025 hold-out using models trained on 2019-2022 only.
For live use the model should have seen the recent price regime. The live paper-trading run is then a clean forward test
of a model that is frozen at deployment time.

XGBoost settings are those of your deployed live model (300 trees, depth 4, learning rate 0.03, subsample/colsample 0.8,
scale_pos_weight = losers / winners). Random Forest settings are those used in the backtest notebook (300 trees, max depth 6,
min 20 samples per leaf, balanced_subsample class weights).
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

FEATURE_COLS = ["ema_dist_pct", "ema200_dist_pct", "consec_count", "dir_encoded", "momentum_3", "momentum_5",
                "momentum_10", "volatility_10", "adx_strength", "up_ratio_5", "up_ratio_10", "brick_return"]
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THRESHOLDS = [0.55, 0.60, 0.65]


def fit_one(tf):
    path = os.path.join(BASE, "data", f"candidates_{tf}.csv")
    if not os.path.exists(path):
        print(f"[{tf}] MISSING {path}")
        return False
    df = pd.read_csv(path, parse_dates=["entry_time"])
    need = FEATURE_COLS + ["win"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        print(f"[{tf}] candidates file is missing columns: {miss}")
        return False
    df = df.dropna(subset=need)
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df["win"].to_numpy().astype(int)
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    spw = neg / pos
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    models = {
        "xgb": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=spw, objective="binary:logistic", eval_metric="logloss", random_state=42, n_jobs=-1),
        "rf": RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=20, class_weight="balanced_subsample",
                                     n_jobs=-1, random_state=42),
    }
    print(f"\n[{tf}] fitting on {len(df):,} signals | win rate {pos/len(y):.3f} | scale_pos_weight {spw:.3f}")
    os.makedirs(os.path.join(BASE, "models"), exist_ok=True)
    years = df["entry_time"].dt.year.to_numpy()
    for key, model in models.items():
        model.fit(Xs, y)
        prob = model.predict_proba(Xs)[:, 1]
        print(f"[{tf}] {key.upper()}: share of signals scoring >= each threshold, by year (in-sample sanity check - should NOT be silent in recent years)")
        rows = []
        for yr in sorted(set(years)):
            g = prob[years == yr]
            rows.append([yr, len(g)] + [round(float((g >= t).mean()), 3) for t in THRESHOLDS])
        print(pd.DataFrame(rows, columns=["year", "signals"] + [f">={t:.2f}" for t in THRESHOLDS]).to_string(index=False))
        out = os.path.join(BASE, "models", f"{key}_{tf}_live.pkl")
        with open(out, "wb") as f:
            pickle.dump({"model": model, "scaler": scaler,
                         "meta": {"timeframe": tf, "model_type": key.upper(), "n_signals": int(len(df)), "win_rate": pos / len(y),
                                  "fitted_on": "all historical signals 2019-2025", "features": FEATURE_COLS}}, f)
        print(f"[{tf}] saved {out}")
    return True


if __name__ == "__main__":
    ok = [fit_one(tf) for tf in ["3m", "1h"]]
    sys.exit(0 if all(ok) else 1)
