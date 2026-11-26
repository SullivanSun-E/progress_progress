"""Backtest saved XGBoost probabilities against 10-minute Polymarket prices.

The tuned daily forecast is decided at 00:10. The hourly forecast is decided at
h:10, and the summary also records the same signals priced 70 minutes later.
"""
import os

import pandas as pd

import xgb_common as C

OUT = os.path.join(C.RESULT, "backtest")


def daily_quotes(predictions, column, sigma, markets):
    rows = []
    indexed = predictions.set_index("date")
    usable = markets[markets.obs_date.isin(indexed.index)]
    for date, group in usable.groupby("obs_date"):
        probability = C.gauss_bracket_probs(indexed.loc[date, column], sigma, group.lo.to_numpy(), group.hi.to_numpy())
        total = probability.sum()
        if total > 0:
            probability = probability / total
        for bracket, value in zip(group.bracket, probability):
            rows.append({"date": date, "hour": 0, "time_hkt": date, "bracket": bracket, "model_p": float(value)})
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    markets = C.load_markets()
    prices = C.load_prices()
    summaries = []
    first_trades = []

    daily_path = os.path.join(C.RESULT, "daily", "xgb_daily_predictions.csv")
    if os.path.exists(daily_path):
        daily = pd.read_csv(daily_path, parse_dates=["date"])
        test = daily[daily.split == "test"]
        settings = pd.read_csv(os.path.join(C.RESULT, "daily", "xgb_daily_settings.csv")).set_index("version")
        for version, column in (("default", "pred_default"), ("tuned", "pred_tuned")):
            quotes = daily_quotes(test, column, float(settings.loc[version, "sigma"]), markets)
            _, first, summary = C.backtest(quotes, prices, markets, 10, f"XGB daily {version}")
            summaries.append(summary)
            first_trades.append(first)
            print(f"XGB daily {version}: first-signal PnL {summary['first_signal_pnl']:.2f}")

    hourly_path = os.path.join(C.RESULT, "hourly", "xgb_predictions.csv")
    if os.path.exists(hourly_path):
        hourly = pd.read_csv(hourly_path, parse_dates=["date", "time_hkt"])
        _, first, summary = C.backtest(hourly, prices, markets, 10, "XGB hourly tuned")
        late = C.backtest(hourly, prices, markets, 70, "XGB hourly tuned")[2]
        summary["first_signal_pnl_70min"] = late["first_signal_pnl"]
        summaries.append(summary)
        first_trades.append(first)
        print(f"XGB hourly tuned: first-signal PnL {summary['first_signal_pnl']:.2f} | +70 min {late['first_signal_pnl']:.2f}")

    if not summaries:
        raise FileNotFoundError("No saved XGBoost predictions were found to backtest.")
    pd.DataFrame(summaries).to_csv(os.path.join(OUT, "xgb_backtest_summary.csv"), index=False)
    pd.concat(first_trades, ignore_index=True).to_csv(os.path.join(OUT, "xgb_backtest_first_signal_trades.csv"), index=False)
    print("saved", OUT)


if __name__ == "__main__":
    main()
