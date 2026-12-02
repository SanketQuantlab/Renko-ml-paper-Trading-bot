# Renko + ML Paper-Trading Bot (BTCUSDT)

A research project that tests a **Renko-based trend-following strategy** on Bitcoin and uses
**machine learning (XGBoost and Random Forest)** to filter the signals. The bot runs as a
**paper trader only**: it uses public Binance market data and places **no real orders**.

> **Disclaimer:** This is an educational research project, not financial advice.
> Backtest and paper-trading results do not guarantee future performance.

## What it does

1. Builds Renko bricks ($100 bricks) from BTCUSDT candles on two timeframes: **3-minute** and **1-hour**.
2. Generates a long signal when an UP brick closes above the EMA(34) after at least 4 consecutive UP bricks.
3. Applies a market-regime filter computed from 1-minute candles (EMA 200 and ADX 14).
4. Scores each signal with an ML model that estimates the probability of a winning trade, using 12 engineered features.
5. Runs **7 independent paper traders** on the same signals so the variants can be compared fairly:

| Variant | Rule |
|---|---|
| `NO_ML` | Takes every signal that passes the technical and regime filters |
| `XGB_055` / `XGB_060` / `XGB_065` | Takes the signal only if the XGBoost win-probability is at least 0.55 / 0.60 / 0.65 |
| `RF_055` / `RF_060` / `RF_065` | Same, using the Random Forest model |

**Trade rules (paper):** stop-loss 2%, take-profit 6%, trailing stop 3%, fee 0.1% per side,
fixed notional of $10,000 per trade (not compounded). All results are stored in MySQL.

## Project structure

```
app/
  strategy_core.py   Strategy rules: Renko signals, regime filter, features, exits, P&L
  binance_feed.py    Binance REST history + WebSocket live candles
  db_store.py        MySQL storage layer (with local file fallback)
  bot.py             The bot: python bot.py --tf 3m | 1h   (add --check for a self-test)
  refit_models.py    Trains the XGBoost and Random Forest models from data/candidates_<tf>.csv
data/                Training data (not included in the repo)
models/              Trained model files (not included in the repo)
setup_database.sh    Creates/upgrades the research_3m and research_1h MySQL databases (safe to re-run)
research-bot@.service  systemd template for running research-bot@3m and research-bot@1h
.env.example         Template for database settings
requirements.txt     Python dependencies
```

## Validation approach

- Models were trained on signals from **2019-2022** and tested on a **2023-2025 hold-out**.
- For the live run, the models are refit on all 2019-2025 signals and then **frozen**, so the
  live paper-trading run acts as a clean forward test.

## Backtest results

> TODO: fill in with your own numbers and add the equity curve image in a `results/` folder.

| Variant | Trades | Win rate | Profit factor | Max drawdown | Sharpe |
|---|---|---|---|---|---|
| NO_ML | | | | | |
| XGB_060 | | | | | |
| RF_060 | | | | | |

## Setup

Requires Python 3.9+ and MySQL.

```bash
git clone https://github.com/YOUR-USERNAME/renko-ml-paper-trading-bot.git research_bot
cd research_bot
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # then edit .env and set DB_PASSWORD
DBPW=your_password bash setup_database.sh   # first time only: creates DBs and the research_user login
```

Place `candidates_3m.csv` and `candidates_1h.csv` (exported from the backtest notebook) in `data/`, then:

```bash
cd app
python refit_models.py            # builds models/*.pkl
python bot.py --tf 3m --check     # self-test: connectivity, models, database
python bot.py --tf 3m             # run the 3-minute bot
python bot.py --tf 1h             # run the 1-hour bot
```

To run continuously on a Linux server, copy `research-bot@.service` to `/etc/systemd/system/`,
adjust the paths and user inside it, then:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now research-bot@3m research-bot@1h
```

## Limitations

- Paper trading assumes fills at signal prices, so real slippage and latency are not modelled.
- Only one asset (BTCUSDT) and one market period were studied.
- Results depend on the 2019-2025 regime; crypto market behaviour can change.
- Refitting on all history before deployment means the live run is the only truly out-of-sample test.

## Future improvements

- Walk-forward re-training instead of a single train/test split
- Add slippage and a realistic order-book fill model
- Test on more assets (ETH, Nifty futures) and more timeframes
- Add a dashboard for the live paper-trading results

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, MySQL, Binance WebSocket/REST API, systemd
