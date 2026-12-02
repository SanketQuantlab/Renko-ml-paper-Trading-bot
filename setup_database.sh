#!/bin/bash
# setup_database.sh - creates OR upgrades the research databases. Safe to run repeatedly; never deletes data.
#   First time:  DBPW=yourpassword bash setup_database.sh     (also creates the research_user login)
#   Upgrade:     bash setup_database.sh                       (adds the Random Forest columns/tables if missing)
set -e
SQLCMD="sudo mysql"
[ "$(id -u)" = "0" ] && SQLCMD="mysql"

add_col() {  # db table column definition
  local n
  n=$($SQLCMD -N -e "SELECT COUNT(*) FROM information_schema.columns WHERE table_schema='$1' AND table_name='$2' AND column_name='$3'")
  if [ "$n" = "0" ]; then $SQLCMD "$1" -e "ALTER TABLE $2 ADD COLUMN $3 $4"; echo "  added column $2.$3"; fi
}

for DB in research_3m research_1h; do
  echo "== $DB =="
  $SQLCMD -e "CREATE DATABASE IF NOT EXISTS $DB CHARACTER SET utf8mb4;"
  $SQLCMD "$DB" <<SQL
CREATE TABLE IF NOT EXISTS bot_runs (run_id INT AUTO_INCREMENT PRIMARY KEY, timeframe VARCHAR(8) NOT NULL,
  started_at DATETIME NOT NULL, model_file VARCHAR(255), config_json TEXT, code_version VARCHAR(64));
CREATE TABLE IF NOT EXISTS candles (timeframe VARCHAR(8) NOT NULL, open_time DATETIME NOT NULL, open_price DOUBLE,
  high_price DOUBLE, low_price DOUBLE, close_price DOUBLE, volume DOUBLE, PRIMARY KEY (timeframe, open_time));
CREATE TABLE IF NOT EXISTS bricks (brick_num INT PRIMARY KEY, candle_time DATETIME NOT NULL, direction VARCHAR(4) NOT NULL,
  open_price DOUBLE, close_price DOUBLE);
CREATE TABLE IF NOT EXISTS signals (signal_id BIGINT AUTO_INCREMENT PRIMARY KEY, candle_time DATETIME NOT NULL,
  brick_num INT NOT NULL, price DOUBLE NOT NULL, in_uptrend TINYINT, is_trending TINYINT, regime_pass TINYINT,
  ema_dist_pct DOUBLE, ema200_dist_pct DOUBLE, consec_count DOUBLE, dir_encoded DOUBLE, momentum_3 DOUBLE,
  momentum_5 DOUBLE, momentum_10 DOUBLE, volatility_10 DOUBLE, adx_strength DOUBLE, up_ratio_5 DOUBLE,
  up_ratio_10 DOUBLE, brick_return DOUBLE, xgb_probability DOUBLE NULL, dec_noml VARCHAR(24), dec_xgb_055 VARCHAR(24),
  dec_xgb_060 VARCHAR(24), dec_xgb_065 VARCHAR(24), UNIQUE KEY uq_signal (candle_time, brick_num));
CREATE TABLE IF NOT EXISTS positions (variant VARCHAR(16) PRIMARY KEY, status VARCHAR(8) NOT NULL, signal_id BIGINT NULL,
  entry_time DATETIME NULL, entry_price DOUBLE NULL, peak_price DOUBLE NULL, last_price DOUBLE NULL,
  unrealized_pnl_pct DOUBLE NULL, updated_at DATETIME NOT NULL);
CREATE TABLE IF NOT EXISTS heartbeat (bot_name VARCHAR(32) PRIMARY KEY, last_candle_time DATETIME,
  last_seen_at DATETIME, status VARCHAR(16));
SQL
  # --- Random Forest additions (second model) ---
  $SQLCMD "$DB" -e "ALTER TABLE bot_runs MODIFY model_file VARCHAR(255);"
  add_col "$DB" signals rf_probability "DOUBLE NULL"
  add_col "$DB" signals dec_rf_055 "VARCHAR(24)"
  add_col "$DB" signals dec_rf_060 "VARCHAR(24)"
  add_col "$DB" signals dec_rf_065 "VARCHAR(24)"
  for T in noml xgb_055 xgb_060 xgb_065 rf_055 rf_060 rf_065; do
    $SQLCMD "$DB" -e "CREATE TABLE IF NOT EXISTS trades_$T (trade_id CHAR(36) PRIMARY KEY, signal_id BIGINT NULL, entry_time DATETIME NOT NULL,
      exit_time DATETIME NOT NULL, entry_price DOUBLE NOT NULL, exit_price DOUBLE NOT NULL, net_pnl DOUBLE NOT NULL,
      pnl_pct DOUBLE NOT NULL, exit_reason VARCHAR(20) NOT NULL, holding_minutes DOUBLE, ml_probability DOUBLE NULL);"
  done
  $SQLCMD "$DB" -e "INSERT IGNORE INTO positions (variant, status, updated_at) VALUES
    ('NO_ML','FLAT',NOW()),('XGB_055','FLAT',NOW()),('XGB_060','FLAT',NOW()),('XGB_065','FLAT',NOW()),
    ('RF_055','FLAT',NOW()),('RF_060','FLAT',NOW()),('RF_065','FLAT',NOW());"
  echo "  tables: $($SQLCMD -N -e "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema='$DB'")"
done

if [ -n "$DBPW" ]; then
  $SQLCMD -e "CREATE USER IF NOT EXISTS 'research_user'@'localhost' IDENTIFIED BY '$DBPW';
  GRANT ALL PRIVILEGES ON research_3m.* TO 'research_user'@'localhost';
  GRANT ALL PRIVILEGES ON research_1h.* TO 'research_user'@'localhost'; FLUSH PRIVILEGES;"
  echo "research_user created/updated."
fi
echo "Done."
