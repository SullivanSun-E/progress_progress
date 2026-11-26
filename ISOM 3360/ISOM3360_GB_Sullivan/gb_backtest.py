"""Backtest saved Gradient Boosting probabilities against 10-minute Polymarket prices.

Daily default, daily tuned, and calibrated quantile forecasts are decided at 00:10.
The tuned hourly forecast is decided at h:10, and the summary also records the
same signals priced 70 minutes later.
"""
import os

import numpy as np
import pandas as pd

import gb_common as C

OUT = os.path.join(C.RESULT, "backtest")


def normal_quotes(predictions, column, sigma, markets):
    rows = []
    indexed = predictions.set_index("date")
    usable = markets[markets.obs_date.isin(indexed.index)]
    for date, group in usable.groupby("obs_date"):
        probability = C.gauss_bracket_probs(indexed.loc[date, column], sigma, group.lo.to_numpy(), group.hi.to_numpy())
        total = probability.sum()
        if total > 0:
            probability = probability / total
        for bracket, value in zip(group.bracket, probability):
            rows.append({
                "date": date,
                "hour": 0,
                "time_hkt": date,
                "bracket": bracket,
                "model_p": float(value),
            })
    return pd.DataFrame(rows)


def quantile_quotes(quantiles, markets):
    rows = []
    lookup = {pd.Timestamp(row.date): index for index, row in quantiles.iterrows()}
    for date, group in markets.groupby("obs_date"):
        index = lookup.get(pd.Timestamp(date))
        if index is None:
            continue
        names = [f"q{int(quantile * 100):02d}" for quantile in C.QS]
        matrix = quantiles.iloc[[index]][names].to_numpy()
        lows = group.lo.clip(-60, 60).to_numpy()
        highs = group.hi.clip(-60, 60).to_numpy()
        probability = np.array([
            C.quantile_cdf(matrix, high)[0] - C.quantile_cdf(matrix, low)[0]
            for low, high in zip(lows, highs)
        ])
        total = probability.sum()
        if total > 0:
            probability = probability / total
        for bracket, value in zip(group.bracket, probability):
            rows.append({
                "date": pd.Timestamp(date),
                "hour": 0,
                "time_hkt": pd.Timestamp(date),
                "bracket": bracket,
                "model_p": float(value),
            })
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    markets = C.load_markets()
    prices = C.load_prices()
    daily = pd.read_csv(os.path.join(C.RESULT, "daily", "gb_daily_predictions.csv"), parse_dates=["date"])
    test_daily = daily[daily.split == "test"].copy()
    settings = pd.read_csv(os.path.join(C.RESULT, "daily", "gb_daily_settings.csv")).set_index("version")
    quantiles = pd.read_csv(os.path.join(C.RESULT, "quantile", "gb_quantile_predictions.csv"), parse_dates=["date"])
    test_quantiles = quantiles[quantiles.split == "test"].reset_index(drop=True)

    jobs = [
        ("GB daily default", normal_quotes(test_daily, "pred_default", float(settings.loc["default", "sigma"]), markets), 10),
        ("GB daily tuned", normal_quotes(test_daily, "pred_tuned", float(settings.loc["tuned", "sigma"]), markets), 10),
        ("GB daily quantile", quantile_quotes(test_quantiles, markets), 10),
    ]
    hourly_path = os.path.join(C.RESULT, "hourly", "gb_hourly_bracket_probs.csv")
    if os.path.exists(hourly_path):
        hourly = pd.read_csv(hourly_path, parse_dates=["date", "time_hkt"])
        jobs.append(("GB hourly tuned", hourly, 10))

    summaries = []
    first_trades = []
    for label, quotes, lag in jobs:
        _, first, summary = C.backtest(quotes, prices, markets, lag, label)
        if label == "GB hourly tuned":
            late = C.backtest(quotes, prices, markets, 70, label)[2]
            summary["first_signal_pnl_70min"] = late["first_signal_pnl"]
        summaries.append(summary)
        first_trades.append(first)
        print(f"{label}: first-signal PnL {summary['first_signal_pnl']:.2f} on {summary['first_signal_trades']} trades")

    pd.DataFrame(summaries).to_csv(os.path.join(OUT, "gb_backtest_summary.csv"), index=False)
    pd.concat(first_trades, ignore_index=True).to_csv(os.path.join(OUT, "gb_backtest_first_signal_trades.csv"), index=False)
    print("saved", OUT)


if __name__ == "__main__":
    main()
