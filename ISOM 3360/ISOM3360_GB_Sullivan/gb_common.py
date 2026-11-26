"""Shared paths, scores, and the Polymarket backtest for the Gradient Boosting track."""
import os

import numpy as np
import pandas as pd
from scipy.stats import norm

import xgb_features as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULT = os.path.join(HERE, "RESULT")
OUTPUTS = os.path.join(HERE, "outputs")

TRAINING_SET = os.path.join(DATA, "hko_training_set.csv")
HOURLY_FRAME = os.path.join(DATA, "hourly_frame.csv")
DAILY_TABLE = os.path.join(DATA, "daily_table.csv")
PM_MARKETS = os.path.join(DATA, "pm_markets_cleaned.csv")
PM_PRICES_10MIN = os.path.join(DATA, "pm_price_10min.csv")

EXCLUDED = {"2026-03-13", "2026-03-14", "2026-05-18", "2026-05-19"}
FEE = 0.05
MIN_EDGE = 0.05
TARGET = "target_max_temp_c"
TEST_END = "2026-11-23"
QS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


def rmse(predicted, actual):
    predicted = np.asarray(predicted, float)
    actual = np.asarray(actual, float)
    return float(np.sqrt(np.mean((predicted - actual) ** 2)))


def point_metrics(predicted, actual):
    predicted = np.asarray(predicted, float)
    actual = np.asarray(actual, float)
    error = predicted - actual
    return {
        "n": int(len(error)),
        "SSE": float((error ** 2).sum()),
        "RMSE": float(np.sqrt((error ** 2).mean())),
        "MAE": float(np.abs(error).mean()),
        "bias": float(error.mean()),
        "bracket_hit": float((np.floor(predicted) == np.floor(actual)).mean()),
    }


def gauss_bracket_probs(mu, sigma, lo, hi):
    """P(floor(max) in [lo, hi)) for a Normal(mu, sigma) forecast. lo/hi may be infinite."""
    mu = np.asarray(mu, float)
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    return np.clip(norm.cdf((hi - mu) / sigma) - norm.cdf((lo - mu) / sigma), 0, 1)


def gauss_bracket_logloss(mu, sigma, actual):
    actual = np.asarray(actual, float)
    bracket = np.floor(actual)
    probability = gauss_bracket_probs(mu, sigma, bracket, bracket + 1)
    return float(-np.mean(np.log(np.clip(probability, 1e-6, 1))))


def mlogloss(probabilities, labels):
    labels = np.asarray(labels, int)
    chosen = probabilities[np.arange(len(labels)), labels]
    return float(-np.mean(np.log(np.clip(chosen, 1e-6, 1))))


def quantile_cdf(quantiles, x):
    """Piecewise-linear CDF from the seven quantiles, with Normal tails outside 5% and 95%."""
    spread = np.maximum((quantiles[:, -1] - quantiles[:, 0]) / (2 * 1.645), 0.3)
    knots_x = np.column_stack([quantiles[:, 0] - 3 * spread, quantiles, quantiles[:, -1] + 3 * spread])
    knots_p = np.r_[0.0013, QS, 0.9987]
    if np.ndim(x) == 0:
        x = np.broadcast_to(np.asarray(x, float), (len(quantiles),))
    else:
        x = np.asarray(x, float)
    return np.array([
        np.interp(value, knots, knots_p, left=0, right=1)
        for value, knots in zip(x, knots_x)
    ])


def load_markets():
    markets = pd.read_csv(PM_MARKETS, parse_dates=["obs_date"])
    keep = ~markets.event_slug.str.startswith("arch-")
    keep &= ~markets.obs_date.dt.strftime("%Y-%m-%d").isin(EXCLUDED)
    markets = markets.loc[keep].copy()
    bounds = markets.bracket.apply(F.bracket_bounds)
    markets["lo"] = [item[0] for item in bounds]
    markets["hi"] = [item[1] for item in bounds]
    return markets


def load_prices():
    if not os.path.exists(PM_PRICES_10MIN):
        raise FileNotFoundError(
            f"Missing {PM_PRICES_10MIN}. The backtest reads 10-minute Yes prices and does not download them."
        )
    return pd.read_csv(PM_PRICES_10MIN, parse_dates=["obs_date", "time_hkt"]).rename(columns={"obs_date": "date"})


def backtest(predictions, prices, markets, lag_minutes, label, seed=0):
    """Score one row per qualifying quote, then keep the first signal for each date, bracket, and side.

    predictions columns: date, hour, time_hkt, bracket, model_p.
    The traded price is the last 10-minute price at or before time_hkt + lag_minutes.
    """
    winners = markets[markets.resolved_yes == 1][["obs_date", "bracket"]].rename(
        columns={"obs_date": "date", "bracket": "winner"}
    )
    quotes = predictions.copy()
    quotes["cut"] = quotes.time_hkt + pd.Timedelta(minutes=lag_minutes)
    quotes = quotes.sort_values("cut")
    price_history = prices.sort_values("time_hkt")
    merged = pd.merge_asof(
        quotes,
        price_history[["date", "bracket", "time_hkt", "yes_price"]].rename(columns={"time_hkt": "price_time"}),
        left_on="cut",
        right_on="price_time",
        by=["date", "bracket"],
        direction="backward",
    )
    merged = merged.merge(winners, on="date", how="inner").dropna(subset=["yes_price"])
    merged["won"] = (merged.bracket == merged.winner).astype(int)
    tradable = merged[(merged.yes_price >= 0.01) & (merged.yes_price <= 0.99)].copy()
    tradable["fee"] = FEE * tradable.yes_price * (1 - tradable.yes_price)
    tradable["edge_yes"] = tradable.model_p - tradable.yes_price - tradable.fee
    tradable["edge_no"] = (1 - tradable.model_p) - (1 - tradable.yes_price) - tradable.fee
    yes = tradable[tradable.edge_yes > MIN_EDGE].assign(
        side="YES",
        price=lambda frame: frame.yes_price,
        edge=lambda frame: frame.edge_yes,
        pnl=lambda frame: frame.won - frame.yes_price - frame.fee,
    )
    no = tradable[(tradable.edge_no > MIN_EDGE) & ~(tradable.edge_yes > MIN_EDGE)].assign(
        side="NO",
        price=lambda frame: 1 - frame.yes_price,
        edge=lambda frame: frame.edge_no,
        pnl=lambda frame: (1 - frame.won) - (1 - frame.yes_price) - frame.fee,
    )
    columns = ["date", "hour", "bracket", "side", "price", "model_p", "fee", "edge", "won", "pnl"]
    trades = pd.concat([yes, no])[columns].sort_values(["date", "hour", "bracket"])
    first = (
        trades.sort_values("hour", kind="stable")
        .drop_duplicates(["date", "bracket", "side"])
        .sort_values(["date", "hour", "bracket"])
    )
    rng = np.random.default_rng(seed)
    per_day = first.groupby("date").pnl.sum().reindex(sorted(merged.date.unique()), fill_value=0.0)
    if len(per_day):
        bootstrap = [per_day.iloc[rng.integers(0, len(per_day), len(per_day))].sum() for _ in range(5000)]
    else:
        bootstrap = [0.0]
    summary = {
        "model": label,
        "days": int(merged.date.nunique()),
        "all_quote_trades": len(trades),
        "all_quote_pnl": float(trades.pnl.sum()) if len(trades) else 0.0,
        "first_signal_trades": len(first),
        "yes": int((first.side == "YES").sum()) if len(first) else 0,
        "no": int((first.side == "NO").sum()) if len(first) else 0,
        "first_signal_pnl": float(first.pnl.sum()) if len(first) else 0.0,
        "pnl_per_trade": float(first.pnl.mean()) if len(first) else np.nan,
        "win_rate": float((first.pnl > 0).mean()) if len(first) else np.nan,
        "pnl_95_low": float(np.percentile(bootstrap, 2.5)),
        "pnl_95_high": float(np.percentile(bootstrap, 97.5)),
        "expected_edge": float(first.edge.mean()) if len(first) else np.nan,
    }
    return trades.assign(model=label), first.assign(model=label), summary
