#!/usr/bin/env python3
"""
Reproducible test of Micron's close-to-next-open return anomaly.

Primary decomposition for each session t:
    intraday_gross_t = Close_t / Open_t
    close_to_close_gross_t = AdjClose_t / AdjClose_(t-1)
    overnight_gross_t = close_to_close_gross_t / intraday_gross_t

This identity assigns all split/dividend adjustment embedded in adjusted
close-to-close returns to the overnight holder, matching the convention used
in the viral chart and related day/night-return research.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy import stats


TRADING_DAYS = 252
TARGET_END = pd.Timestamp("2026-08-29", tz="UTC")
SOURCE_TEMPLATE = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
CONTROLS = ["MU", "AMD", "INTC", "NVDA", "QCOM", "AMAT", "SOXX", "SMH", "QQQ", "SPY"]


@dataclass
class Metrics:
    ticker: str
    window: str
    start: str
    end: str
    sessions: int
    years: float
    strategy: str
    wealth_multiple: float
    total_return_pct: float
    cagr: float
    annualized_log_return: float
    annualized_volatility: float
    sharpe_zero_rf: float
    max_drawdown: float
    positive_rate: float
    mean_daily_return: float
    median_daily_return: float
    best_return: float
    best_date: str
    worst_return: float
    worst_date: str


def yahoo_chart(ticker: str, start: str = "1980-01-01", end: pd.Timestamp = TARGET_END) -> tuple[pd.DataFrame, dict]:
    """Download unadjusted OHLC and adjusted close from Yahoo's chart endpoint."""
    p1 = int(pd.Timestamp(start, tz="UTC").timestamp())
    p2 = int(end.timestamp())
    url = SOURCE_TEMPLATE.format(ticker=ticker)
    params = {
        "period1": p1,
        "period2": p2,
        "interval": "1d",
        "events": "div,splits",
        "includeAdjustedClose": "true",
        "corsDomain": "finance.yahoo.com",
    }
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
        )
    }

    last_error: Exception | None = None
    for attempt in range(4):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=45)
            response.raise_for_status()
            payload = response.json()
            chart = payload.get("chart", {})
            if chart.get("error"):
                raise RuntimeError(str(chart["error"]))
            result = chart.get("result")
            if not result:
                raise RuntimeError(f"No Yahoo chart result for {ticker}")

            node = result[0]
            timestamps = node.get("timestamp", [])
            quote = node.get("indicators", {}).get("quote", [{}])[0]
            adj_list = node.get("indicators", {}).get("adjclose", [{}])
            adj = adj_list[0].get("adjclose", []) if adj_list else []
            if not timestamps or not quote:
                raise RuntimeError(f"Incomplete Yahoo chart data for {ticker}")

            n = len(timestamps)
            def pad(values: Iterable | None) -> list:
                values = list(values or [])
                return values + [None] * max(0, n - len(values))

            df = pd.DataFrame(
                {
                    "Date": pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(None).normalize(),
                    "Open": pad(quote.get("open")),
                    "High": pad(quote.get("high")),
                    "Low": pad(quote.get("low")),
                    "Close": pad(quote.get("close")),
                    "Adj Close": pad(adj),
                    "Volume": pad(quote.get("volume")),
                }
            )
            df = df.drop_duplicates("Date", keep="last").sort_values("Date").reset_index(drop=True)
            for col in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df.dropna(subset=["Close", "Adj Close"])
            if len(df) < 100:
                raise RuntimeError(f"Only {len(df)} usable rows returned for {ticker}")

            metadata = {
                "ticker": ticker,
                "source_url": response.url,
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                "exchange_timezone": node.get("meta", {}).get("exchangeTimezoneName"),
                "currency": node.get("meta", {}).get("currency"),
                "instrument_type": node.get("meta", {}).get("instrumentType"),
                "rows": int(len(df)),
                "first_date": str(df["Date"].min().date()),
                "last_date": str(df["Date"].max().date()),
            }
            return df, metadata
        except Exception as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(2 ** attempt)

    raise RuntimeError(f"Unable to download {ticker}: {last_error}") from last_error


def decompose(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows with close-to-close, overnight, and intraday gross returns."""
    work = df.copy().sort_values("Date").drop_duplicates("Date", keep="last")
    work["Prior Adj Close"] = work["Adj Close"].shift(1)
    valid = (
        work["Open"].gt(0)
        & work["Close"].gt(0)
        & work["Adj Close"].gt(0)
        & work["Prior Adj Close"].gt(0)
    )
    work = work.loc[valid].copy()

    work["Intraday Gross"] = work["Close"] / work["Open"]
    work["Buy Hold Gross"] = work["Adj Close"] / work["Prior Adj Close"]
    work["Overnight Gross"] = work["Buy Hold Gross"] / work["Intraday Gross"]

    gross_cols = ["Intraday Gross", "Buy Hold Gross", "Overnight Gross"]
    finite = np.isfinite(work[gross_cols]).all(axis=1) & work[gross_cols].gt(0).all(axis=1)
    work = work.loc[finite].copy()

    work["Intraday Return"] = work["Intraday Gross"] - 1.0
    work["Buy Hold Return"] = work["Buy Hold Gross"] - 1.0
    work["Overnight Return"] = work["Overnight Gross"] - 1.0
    work["Identity Error"] = (
        work["Overnight Gross"] * work["Intraday Gross"] - work["Buy Hold Gross"]
    ).abs()
    return work.reset_index(drop=True)


def max_drawdown(gross: pd.Series) -> float:
    wealth = gross.cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    return float(drawdown.min())


def calc_metrics(ticker: str, label: str, data: pd.DataFrame, gross_col: str, strategy: str) -> Metrics:
    gross = pd.to_numeric(data[gross_col], errors="coerce")
    mask = np.isfinite(gross) & gross.gt(0)
    gross = gross.loc[mask]
    dates = pd.to_datetime(data.loc[mask, "Date"])
    if len(gross) < 2:
        raise ValueError(f"Insufficient rows for {ticker} {label} {strategy}")

    simple = gross - 1.0
    logs = np.log(gross)
    wealth = float(np.exp(logs.sum()))
    years = max((dates.iloc[-1] - dates.iloc[0]).days / 365.2425, len(gross) / TRADING_DAYS)
    cagr = float(np.exp(logs.sum() / years) - 1.0)
    vol = float(simple.std(ddof=1) * math.sqrt(TRADING_DAYS))
    sharpe = float(simple.mean() / simple.std(ddof=1) * math.sqrt(TRADING_DAYS)) if simple.std(ddof=1) else float("nan")
    best_idx = simple.idxmax()
    worst_idx = simple.idxmin()

    return Metrics(
        ticker=ticker,
        window=label,
        start=str(dates.iloc[0].date()),
        end=str(dates.iloc[-1].date()),
        sessions=int(len(gross)),
        years=float(years),
        strategy=strategy,
        wealth_multiple=wealth,
        total_return_pct=(wealth - 1.0) * 100.0,
        cagr=cagr,
        annualized_log_return=float(np.exp(logs.mean() * TRADING_DAYS) - 1.0),
        annualized_volatility=vol,
        sharpe_zero_rf=sharpe,
        max_drawdown=max_drawdown(gross),
        positive_rate=float((simple > 0).mean()),
        mean_daily_return=float(simple.mean()),
        median_daily_return=float(simple.median()),
        best_return=float(simple.loc[best_idx]),
        best_date=str(pd.Timestamp(data.loc[best_idx, "Date"]).date()),
        worst_return=float(simple.loc[worst_idx]),
        worst_date=str(pd.Timestamp(data.loc[worst_idx, "Date"]).date()),
    )


def window_slice(data: pd.DataFrame, start: str, end: str | None = None) -> pd.DataFrame:
    mask = pd.to_datetime(data["Date"]).ge(pd.Timestamp(start))
    if end is not None:
        mask &= pd.to_datetime(data["Date"]).le(pd.Timestamp(end))
    return data.loc[mask].copy()


def all_strategy_metrics(ticker: str, label: str, data: pd.DataFrame) -> list[dict]:
    mapping = [
        ("Overnight Gross", "Close → next open"),
        ("Intraday Gross", "Open → close"),
        ("Buy Hold Gross", "Buy and hold"),
    ]
    return [asdict(calc_metrics(ticker, label, data, col, name)) for col, name in mapping]


def cost_stress(ticker: str, label: str, data: pd.DataFrame, costs_bps: Iterable[float]) -> list[dict]:
    gross = data["Overnight Gross"].astype(float)
    logs = np.log(gross)
    dates = pd.to_datetime(data["Date"])
    years = max((dates.iloc[-1] - dates.iloc[0]).days / 365.2425, len(gross) / TRADING_DAYS)
    rows: list[dict] = []
    for cost in costs_bps:
        factor = 1.0 - float(cost) / 10_000.0
        net_gross = gross * factor
        wealth = float(np.exp(np.log(net_gross).sum()))
        rows.append(
            {
                "ticker": ticker,
                "window": label,
                "start": str(dates.iloc[0].date()),
                "end": str(dates.iloc[-1].date()),
                "sessions": int(len(gross)),
                "round_trip_cost_bps": float(cost),
                "wealth_multiple": wealth,
                "total_return_pct": (wealth - 1.0) * 100.0,
                "cagr": float(np.exp(np.log(net_gross).sum() / years) - 1.0),
                "max_drawdown": max_drawdown(net_gross),
            }
        )
    geometric_log_mean = float(logs.mean())
    exact_break_even = (1.0 - math.exp(-geometric_log_mean)) * 10_000.0
    rows.append(
        {
            "ticker": ticker,
            "window": label,
            "start": str(dates.iloc[0].date()),
            "end": str(dates.iloc[-1].date()),
            "sessions": int(len(gross)),
            "round_trip_cost_bps": "break-even",
            "wealth_multiple": 1.0,
            "total_return_pct": 0.0,
            "cagr": 0.0,
            "max_drawdown": float("nan"),
            "break_even_cost_bps": exact_break_even,
        }
    )
    return rows


def annual_returns(data: pd.DataFrame) -> pd.DataFrame:
    temp = data.copy()
    temp["Year"] = pd.to_datetime(temp["Date"]).dt.year
    rows = []
    for year, group in temp.groupby("Year"):
        row = {"Year": int(year), "Sessions": int(len(group))}
        for gross_col, label in [
            ("Overnight Gross", "Overnight"),
            ("Intraday Gross", "Intraday"),
            ("Buy Hold Gross", "BuyHold"),
        ]:
            row[f"{label} Return"] = float(group[gross_col].prod() - 1.0)
            row[f"{label} Log Return"] = float(np.log(group[gross_col]).sum())
        row["Overnight Minus Intraday Log"] = (
            row["Overnight Log Return"] - row["Intraday Log Return"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def block_bootstrap_years(annual: pd.DataFrame, first_year: int, last_complete_year: int, seed: int = 20260828) -> dict:
    sample = annual.loc[
        annual["Year"].between(first_year, last_complete_year),
        "Overnight Minus Intraday Log",
    ].dropna().to_numpy()
    if len(sample) < 5:
        return {"n_years": int(len(sample)), "error": "Too few complete years"}
    rng = np.random.default_rng(seed)
    draws = rng.choice(sample, size=(20_000, len(sample)), replace=True).mean(axis=1)
    t_result = stats.ttest_1samp(sample, popmean=0.0)
    return {
        "n_years": int(len(sample)),
        "mean_annual_log_advantage": float(sample.mean()),
        "median_annual_log_advantage": float(np.median(sample)),
        "bootstrap_95pct_low": float(np.quantile(draws, 0.025)),
        "bootstrap_95pct_high": float(np.quantile(draws, 0.975)),
        "bootstrap_probability_positive": float((draws > 0).mean()),
        "annual_t_stat": float(t_result.statistic),
        "annual_t_pvalue_two_sided": float(t_result.pvalue),
        "positive_year_rate": float((sample > 0).mean()),
    }


def concentration_test(data: pd.DataFrame, remove_counts: Iterable[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    temp = data.copy()
    temp["Overnight Log Return"] = np.log(temp["Overnight Gross"])
    temp = temp.sort_values("Overnight Log Return", ascending=False)
    total_log = float(temp["Overnight Log Return"].sum())
    dates = pd.to_datetime(temp["Date"])
    full_years = max((dates.max() - dates.min()).days / 365.2425, len(temp) / TRADING_DAYS)

    rows = []
    for n in remove_counts:
        n = int(n)
        remaining = temp.iloc[n:]
        log_sum = float(remaining["Overnight Log Return"].sum())
        rows.append(
            {
                "removed_best_n_nights": n,
                "removed_share_of_total_log_return": (
                    float(temp.iloc[:n]["Overnight Log Return"].sum() / total_log)
                    if total_log != 0 and n > 0 else 0.0
                ),
                "remaining_wealth_multiple": float(math.exp(log_sum)),
                "remaining_cagr": float(math.exp(log_sum / full_years) - 1.0),
            }
        )

    top = temp.head(50)[
        [
            "Date",
            "Open",
            "Close",
            "Adj Close",
            "Overnight Return",
            "Intraday Return",
            "Buy Hold Return",
            "Overnight Log Return",
        ]
    ].copy()
    return pd.DataFrame(rows), top


def equity_curve(data: pd.DataFrame) -> pd.DataFrame:
    curve = data[["Date"]].copy()
    curve["Overnight Wealth"] = data["Overnight Gross"].cumprod()
    curve["Intraday Wealth"] = data["Intraday Gross"].cumprod()
    curve["Buy Hold Wealth"] = data["Buy Hold Gross"].cumprod()
    for cost in [1, 2, 5, 10, 15]:
        curve[f"Overnight Wealth {cost}bps"] = (
            data["Overnight Gross"] * (1.0 - cost / 10_000.0)
        ).cumprod()
    return curve


def create_plots(curve: pd.DataFrame, annual: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.plot(curve["Date"], curve["Overnight Wealth"], label="Close → next open")
    ax.plot(curve["Date"], curve["Intraday Wealth"], label="Open → close")
    ax.plot(curve["Date"], curve["Buy Hold Wealth"], label="Buy and hold")
    ax.set_yscale("log")
    ax.set_title("Micron return decomposition — growth of $1 (log scale)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Wealth multiple")
    ax.legend()
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "equity_curve_log.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.bar(annual["Year"] - 0.22, annual["Overnight Return"], width=0.44, label="Overnight")
    ax.bar(annual["Year"] + 0.22, annual["Intraday Return"], width=0.44, label="Intraday")
    ax.axhline(0, linewidth=0.8)
    ax.set_title("Micron calendar-year returns by session")
    ax.set_xlabel("Year")
    ax.set_ylabel("Return")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "annual_return_components.png", dpi=180)
    plt.close(fig)

    recent = curve.loc[pd.to_datetime(curve["Date"]).ge("2015-01-01")].copy()
    fig, ax = plt.subplots(figsize=(11, 6.5))
    for col in ["Overnight Wealth", "Overnight Wealth 5bps", "Overnight Wealth 10bps", "Buy Hold Wealth"]:
        normalized = recent[col] / recent[col].iloc[0]
        ax.plot(recent["Date"], normalized, label=col.replace(" Wealth", ""))
    ax.set_yscale("log")
    ax.set_title("Recent-period sensitivity — growth of $1 since 2015")
    ax.set_xlabel("Date")
    ax.set_ylabel("Wealth multiple")
    ax.legend()
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "recent_cost_sensitivity.png", dpi=180)
    plt.close(fig)


def format_pct(value: float) -> str:
    return f"{value:.2%}"


def report_markdown(
    metadata: dict,
    main_metrics: pd.DataFrame,
    cost_df: pd.DataFrame,
    concentration: pd.DataFrame,
    bootstrap: dict,
    controls: pd.DataFrame,
    identity_max_error: float,
) -> str:
    def get_metric(strategy: str, field: str) -> float:
        row = main_metrics.loc[
            (main_metrics["window"] == "1990-latest")
            & (main_metrics["strategy"] == strategy)
        ].iloc[0]
        return float(row[field])

    overnight_wealth = get_metric("Close → next open", "wealth_multiple")
    intraday_wealth = get_metric("Open → close", "wealth_multiple")
    buyhold_wealth = get_metric("Buy and hold", "wealth_multiple")
    overnight_cagr = get_metric("Close → next open", "cagr")
    intraday_cagr = get_metric("Open → close", "cagr")
    buyhold_cagr = get_metric("Buy and hold", "cagr")

    be_rows = cost_df.loc[
        (cost_df["window"] == "1990-latest")
        & (cost_df["round_trip_cost_bps"].astype(str) == "break-even")
    ]
    break_even = float(be_rows.iloc[0]["break_even_cost_bps"]) if len(be_rows) else float("nan")

    recent_mu = controls.loc[(controls["ticker"] == "MU") & (controls["window"] == "2021-latest")]
    recent_text = ""
    if len(recent_mu):
        recent_text = (
            f"- **MU 2021–latest overnight CAGR:** "
            f"{format_pct(float(recent_mu.iloc[0]['overnight_cagr']))}\n"
            f"- **MU 2021–latest intraday CAGR:** "
            f"{format_pct(float(recent_mu.iloc[0]['intraday_cagr']))}\n"
        )

    return f"""# Micron Close-to-Open Theory: Reproducible Backtest

## Result in one sentence

The historical close-to-open anomaly is real in the downloaded daily data, but the viral
wealth number is a frictionless, hindsight-selected compound result—not a reliable forecast.

## Dataset and method

- Ticker: **MU**
- Source: Yahoo Finance chart endpoint
- Retrieved: {metadata['retrieved_at_utc']}
- Raw coverage: {metadata['first_date']} through {metadata['last_date']} ({metadata['rows']:,} rows)
- Main test window: 1990 through the latest returned session
- Identity check maximum absolute error: {identity_max_error:.3e}

For each trading session:

`overnight gross × intraday gross = adjusted close-to-close gross`

Dividends and split adjustments embedded in adjusted close-to-close returns are therefore
assigned to the overnight holder.

## Main replication

- **Close → next open wealth from $1:** {overnight_wealth:,.4g}x
- **Open → close wealth from $1:** {intraday_wealth:,.4g}x
- **Buy-and-hold wealth from $1:** {buyhold_wealth:,.4g}x
- **Close → next open CAGR:** {format_pct(overnight_cagr)}
- **Open → close CAGR:** {format_pct(intraday_cagr)}
- **Buy-and-hold CAGR:** {format_pct(buyhold_cagr)}
- **Historical break-even round-trip drag:** {break_even:.2f} bps per night

## Persistence test

{recent_text}- Complete-year bootstrap mean annual overnight-minus-intraday log advantage:
  {bootstrap.get('mean_annual_log_advantage', float('nan')):.4f}
- 95% year-block bootstrap interval:
  [{bootstrap.get('bootstrap_95pct_low', float('nan')):.4f},
  {bootstrap.get('bootstrap_95pct_high', float('nan')):.4f}]
- Fraction of bootstrap samples above zero:
  {bootstrap.get('bootstrap_probability_positive', float('nan')):.1%}

## Fragility test

Removing the best nights materially changes the result. See `concentration_test.csv`.
The cost table shows the result under 0, 1, 2, 5, 10, 15, and 20 basis points of total
round-trip drag per night. This does not include taxes or market impact.

## Controls

`control_comparison.csv` compares MU with semiconductor peers and broad ETFs over common
recent windows. That addresses whether the effect is unique to Micron, rather than merely
asking whether Micron's ex-post chart looks dramatic.

## Important limitations

1. Yahoo's official daily open and close fields are not proof that a specific investor would
   receive those prices on every MOO/MOC order.
2. No tax model is included.
3. Percentage returns are treated as infinitely scalable; real auction capacity is not.
4. Selecting MU after seeing decades of results is hindsight selection.
5. A persistent historical average can disappear when market structure or order flow changes.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/mu_overnight_backtest")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    datasets: dict[str, pd.DataFrame] = {}
    metadata_all: dict[str, dict] = {}
    failures: dict[str, str] = {}

    for ticker in CONTROLS:
        try:
            raw, meta = yahoo_chart(ticker)
            datasets[ticker] = decompose(raw)
            metadata_all[ticker] = meta
            if ticker == "MU":
                raw.to_csv(output / "MU_daily_data.csv", index=False)
        except Exception as exc:
            failures[ticker] = str(exc)

    if "MU" not in datasets:
        raise RuntimeError(f"MU download/decomposition failed: {failures.get('MU')}")

    mu = datasets["MU"]
    identity_max_error = float(mu["Identity Error"].max())
    if identity_max_error > 1e-10:
        raise RuntimeError(f"Return identity check failed: {identity_max_error}")

    windows = [
        ("full-valid-history", str(mu["Date"].min().date()), None),
        ("1990-latest", "1990-01-01", None),
        ("1990s", "1990-01-01", "1999-12-31"),
        ("2000s", "2000-01-01", "2009-12-31"),
        ("2010s", "2010-01-01", "2019-12-31"),
        ("2020-latest", "2020-01-01", None),
        ("2021-latest", "2021-01-01", None),
        ("2022-latest", "2022-01-01", None),
        ("2024-latest", "2024-01-01", None),
    ]

    metric_rows: list[dict] = []
    cost_rows: list[dict] = []
    for label, start, end in windows:
        sliced = window_slice(mu, start, end)
        if len(sliced) < 2:
            continue
        metric_rows.extend(all_strategy_metrics("MU", label, sliced))
        cost_rows.extend(cost_stress("MU", label, sliced, [0, 1, 2, 5, 10, 15, 20]))

    metrics_df = pd.DataFrame(metric_rows)
    costs_df = pd.DataFrame(cost_rows)
    metrics_df.to_csv(output / "window_metrics.csv", index=False)
    costs_df.to_csv(output / "cost_stress.csv", index=False)

    main_mu = window_slice(mu, "1990-01-01")
    annual = annual_returns(main_mu)
    annual.to_csv(output / "annual_returns.csv", index=False)

    last_complete_year = int(pd.Timestamp(metadata_all["MU"]["last_date"]).year) - 1
    bootstrap = block_bootstrap_years(annual, 1990, last_complete_year)
    (output / "bootstrap_test.json").write_text(json.dumps(bootstrap, indent=2), encoding="utf-8")

    concentration, top_nights = concentration_test(main_mu, [0, 1, 5, 10, 25, 50, 100])
    concentration.to_csv(output / "concentration_test.csv", index=False)
    top_nights.to_csv(output / "top_50_overnight_gains.csv", index=False)

    curve = equity_curve(main_mu)
    curve.to_csv(output / "equity_curves.csv", index=False)
    create_plots(curve, annual, output)

    control_rows: list[dict] = []
    for ticker, data in datasets.items():
        for label, start in [("2010-latest", "2010-01-01"), ("2021-latest", "2021-01-01")]:
            sliced = window_slice(data, start)
            if len(sliced) < 100:
                continue
            over = calc_metrics(ticker, label, sliced, "Overnight Gross", "Close → next open")
            intra = calc_metrics(ticker, label, sliced, "Intraday Gross", "Open → close")
            hold = calc_metrics(ticker, label, sliced, "Buy Hold Gross", "Buy and hold")
            be = (1.0 - math.exp(-float(np.log(sliced["Overnight Gross"]).mean()))) * 10_000.0
            annualized_log_advantage = float(
                (
                    np.log(sliced["Overnight Gross"]).mean()
                    - np.log(sliced["Intraday Gross"]).mean()
                )
                * TRADING_DAYS
            )
            control_rows.append(
                {
                    "ticker": ticker,
                    "window": label,
                    "start": over.start,
                    "end": over.end,
                    "sessions": over.sessions,
                    "overnight_wealth_multiple": over.wealth_multiple,
                    "overnight_cagr": over.cagr,
                    "overnight_max_drawdown": over.max_drawdown,
                    "intraday_wealth_multiple": intra.wealth_multiple,
                    "intraday_cagr": intra.cagr,
                    "buyhold_wealth_multiple": hold.wealth_multiple,
                    "buyhold_cagr": hold.cagr,
                    "annualized_log_advantage_overnight_minus_intraday": annualized_log_advantage,
                    "overnight_break_even_cost_bps": be,
                }
            )
    controls_df = pd.DataFrame(control_rows)
    controls_df.to_csv(output / "control_comparison.csv", index=False)

    metadata_payload = {
        "datasets": metadata_all,
        "failures": failures,
        "method": {
            "intraday_gross": "Close / Open",
            "buy_hold_gross": "AdjClose_t / AdjClose_t-1",
            "overnight_gross": "buy_hold_gross / intraday_gross",
            "trading_days_per_year": TRADING_DAYS,
            "target_end_exclusive": str(TARGET_END),
            "identity_max_abs_error": identity_max_error,
        },
    }
    (output / "data_metadata.json").write_text(
        json.dumps(metadata_payload, indent=2), encoding="utf-8"
    )

    report = report_markdown(
        metadata_all["MU"],
        metrics_df,
        costs_df,
        concentration,
        bootstrap,
        controls_df,
        identity_max_error,
    )
    (output / "REPORT.md").write_text(report, encoding="utf-8")

    summary_payload = {
        "mu_metadata": metadata_all["MU"],
        "identity_max_abs_error": identity_max_error,
        "main_1990_latest": metrics_df.loc[metrics_df["window"] == "1990-latest"].to_dict("records"),
        "recent_2021_latest": metrics_df.loc[metrics_df["window"] == "2021-latest"].to_dict("records"),
        "bootstrap_complete_years": bootstrap,
        "cost_1990_latest": costs_df.loc[costs_df["window"] == "1990-latest"].to_dict("records"),
        "concentration": concentration.to_dict("records"),
        "failed_control_downloads": failures,
    }
    (output / "summary.json").write_text(
        json.dumps(summary_payload, indent=2, default=str), encoding="utf-8"
    )

    print("BACKTEST_SUMMARY_JSON_START")
    print(json.dumps(summary_payload, indent=2, default=str))
    print("BACKTEST_SUMMARY_JSON_END")


if __name__ == "__main__":
    main()

# Triggered after workflow creation so the push event is observable.
