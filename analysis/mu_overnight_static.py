#!/usr/bin/env python3
"""Reproducible close-to-open backtest for Micron (MU).

The core replication uses a commit-pinned, Yahoo-format daily CSV containing
Open, Close, and Adj Close.  A second Stooq OHLC pull is attempted for a more
recent extension.  The Stooq extension excludes dividends because that feed
has no adjusted-close field; it is labeled separately in every output.
"""

from __future__ import annotations

import argparse
import io
import json
import math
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
PINNED_DATA_COMMIT = "4ce3673b2e1a5874ae7d5da5fdd1f26315d0d9e2"
GITHUB_DATA_URL = (
    "https://raw.githubusercontent.com/tukkaLearn/datasets/"
    + PINNED_DATA_COMMIT
    + "/stock/{ticker}.csv"
)
STOOQ_URL = "https://stooq.com/q/d/l/?s={ticker}.us&i=d&d1=19800101&d2=20260828"
CONTROL_TICKERS = ["MU", "AMD", "INTC", "NVDA", "QCOM", "AMAT", "QQQ", "SPY"]
COSTS_BPS = [0, 1, 2, 5, 10, 15, 20]


@dataclass
class Metric:
    source: str
    ticker: str
    window: str
    strategy: str
    start: str
    end: str
    sessions: int
    years: float
    wealth_multiple: float
    total_return_pct: float
    cagr: float
    annualized_volatility: float
    sharpe_zero_rf: float
    max_drawdown: float
    positive_session_rate: float
    mean_session_return: float
    median_session_return: float
    best_session_return: float
    best_date: str
    worst_session_return: float
    worst_date: str


def get_csv(url: str, timeout: int = 60) -> tuple[pd.DataFrame, dict]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
        )
    }
    response = requests.get(url, headers=headers, timeout=timeout)
    response.raise_for_status()
    text = response.text.strip()
    if not text or text.lower().startswith("no data"):
        raise RuntimeError(f"No CSV data returned by {url}")
    frame = pd.read_csv(io.StringIO(text))
    return frame, {
        "url": response.url,
        "status_code": response.status_code,
        "bytes": len(response.content),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    df.columns = [str(col).strip() for col in df.columns]
    lower = {col.lower().replace("_", " "): col for col in df.columns}

    aliases = {
        "date": "Date",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "adj close": "Adj Close",
        "adjclose": "Adj Close",
        "volume": "Volume",
    }
    rename = {}
    for key, canonical in aliases.items():
        if key in lower:
            rename[lower[key]] = canonical
    df = df.rename(columns=rename)

    needed = {"Date", "Open", "Close"}
    missing = needed - set(df.columns)
    if missing:
        raise RuntimeError(f"CSV missing columns: {sorted(missing)}; found {list(df.columns)}")

    if "Adj Close" not in df.columns:
        df["Adj Close"] = df["Close"]

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    for col in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Date", "Open", "Close", "Adj Close"])
    df = df.sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
    return df


def load_pinned(ticker: str) -> tuple[pd.DataFrame, dict]:
    url = GITHUB_DATA_URL.format(ticker=ticker)
    raw, meta = get_csv(url)
    df = normalize_columns(raw)
    meta.update(
        {
            "source": "Pinned GitHub Yahoo-format CSV",
            "ticker": ticker,
            "pinned_commit": PINNED_DATA_COMMIT,
            "rows_after_normalization": int(len(df)),
            "first_date": str(df["Date"].min().date()),
            "last_date": str(df["Date"].max().date()),
            "adjusted_close_available": "Adj Close" in raw.columns,
        }
    )
    return df, meta


def load_stooq(ticker: str) -> tuple[pd.DataFrame, dict]:
    url = STOOQ_URL.format(ticker=ticker.lower())
    raw, meta = get_csv(url)
    df = normalize_columns(raw)
    meta.update(
        {
            "source": "Stooq OHLC current extension (dividends excluded)",
            "ticker": ticker,
            "rows_after_normalization": int(len(df)),
            "first_date": str(df["Date"].min().date()),
            "last_date": str(df["Date"].max().date()),
            "adjusted_close_available": False,
        }
    )
    return df, meta


def decompose(df: pd.DataFrame, use_adjusted_close: bool) -> pd.DataFrame:
    work = df.copy().sort_values("Date").drop_duplicates("Date", keep="last")
    work["Previous Total-Return Close"] = (
        work["Adj Close"].shift(1) if use_adjusted_close else work["Close"].shift(1)
    )
    current_total_return_close = work["Adj Close"] if use_adjusted_close else work["Close"]

    valid = (
        work["Open"].gt(0)
        & work["Close"].gt(0)
        & current_total_return_close.gt(0)
        & work["Previous Total-Return Close"].gt(0)
    )
    work = work.loc[valid].copy()
    current_total_return_close = (
        work["Adj Close"] if use_adjusted_close else work["Close"]
    )

    work["Intraday Gross"] = work["Close"] / work["Open"]
    work["Buy Hold Gross"] = current_total_return_close / work["Previous Total-Return Close"]
    work["Overnight Gross"] = work["Buy Hold Gross"] / work["Intraday Gross"]

    gross_cols = ["Intraday Gross", "Buy Hold Gross", "Overnight Gross"]
    valid_gross = np.isfinite(work[gross_cols]).all(axis=1) & work[gross_cols].gt(0).all(axis=1)
    work = work.loc[valid_gross].copy()
    for name in ["Intraday", "Buy Hold", "Overnight"]:
        work[f"{name} Return"] = work[f"{name} Gross"] - 1.0
    work["Identity Error"] = (
        work["Overnight Gross"] * work["Intraday Gross"] - work["Buy Hold Gross"]
    ).abs()
    return work.reset_index(drop=True)


def subset(df: pd.DataFrame, start: str, end: str | None = None) -> pd.DataFrame:
    mask = df["Date"].ge(pd.Timestamp(start))
    if end:
        mask &= df["Date"].le(pd.Timestamp(end))
    return df.loc[mask].copy()


def max_drawdown(gross: pd.Series) -> float:
    wealth = gross.astype(float).cumprod()
    return float((wealth / wealth.cummax() - 1.0).min())


def metric(source: str, ticker: str, window: str, df: pd.DataFrame, gross_col: str, strategy: str) -> Metric:
    gross = pd.to_numeric(df[gross_col], errors="coerce")
    mask = gross.gt(0) & np.isfinite(gross)
    gross = gross.loc[mask]
    dates = pd.to_datetime(df.loc[mask, "Date"])
    if len(gross) < 2:
        raise ValueError(f"Not enough rows for {ticker} {window} {strategy}")

    simple = gross - 1.0
    logs = np.log(gross)
    calendar_years = (dates.iloc[-1] - dates.iloc[0]).days / 365.2425
    years = max(calendar_years, len(gross) / TRADING_DAYS)
    wealth = float(np.exp(logs.sum()))
    std = float(simple.std(ddof=1))
    best_idx = simple.idxmax()
    worst_idx = simple.idxmin()

    return Metric(
        source=source,
        ticker=ticker,
        window=window,
        strategy=strategy,
        start=str(dates.iloc[0].date()),
        end=str(dates.iloc[-1].date()),
        sessions=int(len(gross)),
        years=float(years),
        wealth_multiple=wealth,
        total_return_pct=(wealth - 1.0) * 100.0,
        cagr=float(np.exp(logs.sum() / years) - 1.0),
        annualized_volatility=std * math.sqrt(TRADING_DAYS),
        sharpe_zero_rf=(float(simple.mean()) / std * math.sqrt(TRADING_DAYS)) if std else float("nan"),
        max_drawdown=max_drawdown(gross),
        positive_session_rate=float((simple > 0).mean()),
        mean_session_return=float(simple.mean()),
        median_session_return=float(simple.median()),
        best_session_return=float(simple.loc[best_idx]),
        best_date=str(pd.Timestamp(df.loc[best_idx, "Date"]).date()),
        worst_session_return=float(simple.loc[worst_idx]),
        worst_date=str(pd.Timestamp(df.loc[worst_idx, "Date"]).date()),
    )


def three_metrics(source: str, ticker: str, window: str, df: pd.DataFrame) -> list[dict]:
    specs = [
        ("Overnight Gross", "Close → next open"),
        ("Intraday Gross", "Open → close"),
        ("Buy Hold Gross", "Buy and hold"),
    ]
    return [asdict(metric(source, ticker, window, df, gross, name)) for gross, name in specs]


def break_even_bps(gross: pd.Series) -> float:
    mean_log = float(np.log(gross.astype(float)).mean())
    return (1.0 - math.exp(-mean_log)) * 10_000.0


def cost_test(source: str, ticker: str, window: str, df: pd.DataFrame, costs: Iterable[float]) -> list[dict]:
    gross = df["Overnight Gross"].astype(float)
    dates = pd.to_datetime(df["Date"])
    years = max((dates.iloc[-1] - dates.iloc[0]).days / 365.2425, len(gross) / TRADING_DAYS)
    rows = []
    for cost in costs:
        net = gross * (1.0 - float(cost) / 10_000.0)
        logs = np.log(net)
        wealth = float(np.exp(logs.sum()))
        rows.append(
            {
                "source": source,
                "ticker": ticker,
                "window": window,
                "round_trip_cost_bps": float(cost),
                "sessions": int(len(net)),
                "wealth_multiple": wealth,
                "total_return_pct": (wealth - 1.0) * 100.0,
                "cagr": float(np.exp(logs.sum() / years) - 1.0),
                "max_drawdown": max_drawdown(net),
            }
        )
    rows.append(
        {
            "source": source,
            "ticker": ticker,
            "window": window,
            "round_trip_cost_bps": "break-even",
            "sessions": int(len(gross)),
            "wealth_multiple": 1.0,
            "total_return_pct": 0.0,
            "cagr": 0.0,
            "max_drawdown": None,
            "break_even_cost_bps": break_even_bps(gross),
        }
    )
    return rows


def annual_table(df: pd.DataFrame) -> pd.DataFrame:
    temp = df.copy()
    temp["Year"] = temp["Date"].dt.year
    rows = []
    for year, group in temp.groupby("Year"):
        row = {"year": int(year), "sessions": int(len(group))}
        for col, label in [
            ("Overnight Gross", "overnight"),
            ("Intraday Gross", "intraday"),
            ("Buy Hold Gross", "buy_hold"),
        ]:
            row[f"{label}_return"] = float(group[col].prod() - 1.0)
            row[f"{label}_log_return"] = float(np.log(group[col]).sum())
        row["overnight_minus_intraday_log"] = (
            row["overnight_log_return"] - row["intraday_log_return"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def yearly_bootstrap(annual: pd.DataFrame, first: int, last: int, seed: int = 20260828) -> dict:
    sample = annual.loc[
        annual["year"].between(first, last), "overnight_minus_intraday_log"
    ].dropna().to_numpy()
    if len(sample) < 5:
        return {"n_years": int(len(sample)), "error": "Too few full years"}
    rng = np.random.default_rng(seed)
    draws = rng.choice(sample, size=(50_000, len(sample)), replace=True).mean(axis=1)
    t = stats.ttest_1samp(sample, popmean=0.0)
    return {
        "n_years": int(len(sample)),
        "mean_annual_log_advantage": float(sample.mean()),
        "median_annual_log_advantage": float(np.median(sample)),
        "positive_year_rate": float((sample > 0).mean()),
        "bootstrap_95pct_low": float(np.quantile(draws, 0.025)),
        "bootstrap_95pct_high": float(np.quantile(draws, 0.975)),
        "bootstrap_probability_mean_positive": float((draws > 0).mean()),
        "t_stat": float(t.statistic),
        "two_sided_p_value": float(t.pvalue),
    }


def concentration(df: pd.DataFrame, remove_counts: Iterable[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    temp = df.copy()
    temp["Overnight Log Return"] = np.log(temp["Overnight Gross"])
    ranked = temp.sort_values("Overnight Log Return", ascending=False)
    total_log = float(ranked["Overnight Log Return"].sum())
    years = max(
        (ranked["Date"].max() - ranked["Date"].min()).days / 365.2425,
        len(ranked) / TRADING_DAYS,
    )
    rows = []
    for n in remove_counts:
        remaining_log = float(ranked.iloc[int(n):]["Overnight Log Return"].sum())
        removed_log = float(ranked.iloc[: int(n)]["Overnight Log Return"].sum())
        rows.append(
            {
                "removed_best_n_nights": int(n),
                "share_of_total_log_return_removed": removed_log / total_log if total_log else 0.0,
                "remaining_wealth_multiple": float(math.exp(remaining_log)),
                "remaining_cagr": float(math.exp(remaining_log / years) - 1.0),
            }
        )
    top = ranked.head(100)[
        ["Date", "Open", "Close", "Adj Close", "Overnight Return", "Intraday Return", "Buy Hold Return"]
    ]
    return pd.DataFrame(rows), top


def rolling_windows(df: pd.DataFrame, years: int = 5) -> pd.DataFrame:
    temp = df.set_index("Date").copy()
    rows = []
    for end in temp.index:
        start = end - pd.DateOffset(years=years)
        sample = temp.loc[(temp.index > start) & (temp.index <= end)]
        if len(sample) < years * 220:
            continue
        over_log = float(np.log(sample["Overnight Gross"]).sum())
        intra_log = float(np.log(sample["Intraday Gross"]).sum())
        elapsed = max((sample.index[-1] - sample.index[0]).days / 365.2425, len(sample) / TRADING_DAYS)
        rows.append(
            {
                "end_date": end,
                "start_date": sample.index[0],
                "sessions": int(len(sample)),
                "overnight_cagr": float(math.exp(over_log / elapsed) - 1.0),
                "intraday_cagr": float(math.exp(intra_log / elapsed) - 1.0),
                "overnight_minus_intraday_annual_log": (over_log - intra_log) / elapsed,
                "overnight_break_even_cost_bps": break_even_bps(sample["Overnight Gross"]),
            }
        )
    return pd.DataFrame(rows)


def make_plots(df: pd.DataFrame, annual: pd.DataFrame, rolling: pd.DataFrame, out: Path) -> None:
    curve = pd.DataFrame({"Date": df["Date"]})
    curve["Overnight"] = df["Overnight Gross"].cumprod()
    curve["Intraday"] = df["Intraday Gross"].cumprod()
    curve["Buy and hold"] = df["Buy Hold Gross"].cumprod()
    for cost in [2, 5, 10, 15]:
        curve[f"Overnight, {cost} bps cost"] = (
            df["Overnight Gross"] * (1.0 - cost / 10_000.0)
        ).cumprod()
    curve.to_csv(out / "equity_curves.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 6.5))
    for col in ["Overnight", "Intraday", "Buy and hold"]:
        ax.plot(curve["Date"], curve[col], label=col)
    ax.set_yscale("log")
    ax.set_title("MU: growth of $1 by trading session")
    ax.set_xlabel("Date")
    ax.set_ylabel("Wealth multiple (log scale)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "01_equity_curve_log.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6.5))
    for col in ["Overnight", "Overnight, 2 bps cost", "Overnight, 5 bps cost", "Overnight, 10 bps cost", "Overnight, 15 bps cost"]:
        ax.plot(curve["Date"], curve[col], label=col)
    ax.set_yscale("log")
    ax.set_title("MU overnight strategy: transaction-cost sensitivity")
    ax.set_xlabel("Date")
    ax.set_ylabel("Wealth multiple (log scale)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "02_cost_sensitivity.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.bar(annual["year"] - 0.2, annual["overnight_return"], width=0.4, label="Overnight")
    ax.bar(annual["year"] + 0.2, annual["intraday_return"], width=0.4, label="Intraday")
    ax.axhline(0, linewidth=0.8)
    ax.set_title("MU calendar-year overnight and intraday returns")
    ax.set_xlabel("Year")
    ax.set_ylabel("Return")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "03_annual_returns.png", dpi=180)
    plt.close(fig)

    if not rolling.empty:
        fig, ax = plt.subplots(figsize=(11, 6.5))
        ax.plot(rolling["end_date"], rolling["overnight_cagr"], label="5-year overnight CAGR")
        ax.plot(rolling["end_date"], rolling["intraday_cagr"], label="5-year intraday CAGR")
        ax.axhline(0, linewidth=0.8)
        ax.set_title("MU rolling 5-year performance: does the effect persist?")
        ax.set_xlabel("Window end")
        ax.set_ylabel("Annualized return")
        ax.legend()
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / "04_rolling_5y.png", dpi=180)
        plt.close(fig)


def pct(value: float) -> str:
    return f"{value:.2%}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/mu_overnight_backtest")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    source_metadata: dict[str, dict] = {}
    failures: dict[str, str] = {}
    all_metrics: list[dict] = []
    all_costs: list[dict] = []
    control_rows: list[dict] = []

    # Core, reproducible replication.
    raw_mu, mu_meta = load_pinned("MU")
    source_metadata["MU_pinned"] = mu_meta
    raw_mu.to_csv(out / "MU_pinned_raw.csv", index=False)
    mu = decompose(raw_mu, use_adjusted_close=True)
    identity_error = float(mu["Identity Error"].max())
    if identity_error > 1e-10:
        raise RuntimeError(f"Return identity failed: {identity_error}")

    main_start = max(pd.Timestamp("1990-01-01"), mu["Date"].min())
    main = mu.loc[mu["Date"].ge(main_start)].copy()
    if len(main) < 1000:
        raise RuntimeError(f"Only {len(main)} valid MU rows after {main_start.date()}")

    windows = [
        ("1990-latest", str(main_start.date()), None),
        ("1990s", "1990-01-01", "1999-12-31"),
        ("2000s", "2000-01-01", "2009-12-31"),
        ("2010s", "2010-01-01", "2019-12-31"),
        ("2010-latest", "2010-01-01", None),
        ("2020-latest", "2020-01-01", None),
        ("2021-latest", "2021-01-01", None),
    ]
    for label, start, end in windows:
        sample = subset(mu, start, end)
        if len(sample) < 2:
            continue
        all_metrics.extend(three_metrics(mu_meta["source"], "MU", label, sample))
        all_costs.extend(cost_test(mu_meta["source"], "MU", label, sample, COSTS_BPS))

    annual = annual_table(main)
    annual.to_csv(out / "annual_returns.csv", index=False)
    last_full_year = int(main["Date"].max().year) - 1
    bootstrap = yearly_bootstrap(annual, int(main_start.year), last_full_year)
    (out / "year_block_bootstrap.json").write_text(json.dumps(bootstrap, indent=2), encoding="utf-8")

    concentration_df, top_nights = concentration(main, [0, 1, 5, 10, 25, 50, 100, 250])
    concentration_df.to_csv(out / "concentration_test.csv", index=False)
    top_nights.to_csv(out / "top_100_overnight_gains.csv", index=False)

    rolling = rolling_windows(main, years=5)
    rolling.to_csv(out / "rolling_5y.csv", index=False)
    make_plots(main, annual, rolling, out)

    # Cross-sectional controls from the same pinned source.
    for ticker in CONTROL_TICKERS:
        try:
            raw, meta = load_pinned(ticker)
            source_metadata[f"{ticker}_pinned"] = meta
            data = decompose(raw, use_adjusted_close=True)
            for label, start in [("2010-latest", "2010-01-01"), ("2021-latest", "2021-01-01")]:
                sample = subset(data, start)
                if len(sample) < 100:
                    continue
                over = metric(meta["source"], ticker, label, sample, "Overnight Gross", "Close → next open")
                intra = metric(meta["source"], ticker, label, sample, "Intraday Gross", "Open → close")
                hold = metric(meta["source"], ticker, label, sample, "Buy Hold Gross", "Buy and hold")
                control_rows.append(
                    {
                        "source": meta["source"],
                        "ticker": ticker,
                        "window": label,
                        "start": over.start,
                        "end": over.end,
                        "sessions": over.sessions,
                        "overnight_cagr": over.cagr,
                        "intraday_cagr": intra.cagr,
                        "buy_hold_cagr": hold.cagr,
                        "overnight_wealth_multiple": over.wealth_multiple,
                        "intraday_wealth_multiple": intra.wealth_multiple,
                        "buy_hold_wealth_multiple": hold.wealth_multiple,
                        "overnight_max_drawdown": over.max_drawdown,
                        "overnight_break_even_cost_bps": break_even_bps(sample["Overnight Gross"]),
                        "annual_log_advantage_overnight_minus_intraday": float(
                            (np.log(sample["Overnight Gross"]).mean() - np.log(sample["Intraday Gross"]).mean())
                            * TRADING_DAYS
                        ),
                    }
                )
        except Exception as exc:
            failures[f"{ticker}_pinned"] = repr(exc)

    # Current extension. Kept separate because Stooq has no adjusted-close/dividend field.
    try:
        stooq_raw, stooq_meta = load_stooq("MU")
        source_metadata["MU_stooq"] = stooq_meta
        stooq_raw.to_csv(out / "MU_stooq_raw.csv", index=False)
        stooq = decompose(stooq_raw, use_adjusted_close=False)
        for label, start in [
            ("Stooq-1990-latest", "1990-01-01"),
            ("Stooq-2010-latest", "2010-01-01"),
            ("Stooq-2021-latest", "2021-01-01"),
            ("Stooq-2024-latest", "2024-01-01"),
        ]:
            sample = subset(stooq, start)
            if len(sample) < 2:
                continue
            all_metrics.extend(three_metrics(stooq_meta["source"], "MU", label, sample))
            all_costs.extend(cost_test(stooq_meta["source"], "MU", label, sample, COSTS_BPS))
    except Exception as exc:
        failures["MU_stooq"] = repr(exc)

    metrics_df = pd.DataFrame(all_metrics)
    costs_df = pd.DataFrame(all_costs)
    controls_df = pd.DataFrame(control_rows)
    metrics_df.to_csv(out / "window_metrics.csv", index=False)
    costs_df.to_csv(out / "cost_stress.csv", index=False)
    controls_df.to_csv(out / "control_comparison.csv", index=False)

    def row(window: str, strategy: str, source_contains: str = "Pinned") -> dict:
        match = metrics_df.loc[
            metrics_df["window"].eq(window)
            & metrics_df["strategy"].eq(strategy)
            & metrics_df["source"].str.contains(source_contains, na=False)
        ]
        return match.iloc[0].to_dict() if len(match) else {}

    core_over = row("1990-latest", "Close → next open")
    core_intra = row("1990-latest", "Open → close")
    core_hold = row("1990-latest", "Buy and hold")
    oos_over = row("2010-latest", "Close → next open")
    recent_over = row("2021-latest", "Close → next open")
    recent_intra = row("2021-latest", "Open → close")

    be_match = costs_df.loc[
        costs_df["window"].eq("1990-latest")
        & costs_df["source"].str.contains("Pinned", na=False)
        & costs_df["round_trip_cost_bps"].astype(str).eq("break-even")
    ]
    core_break_even = float(be_match.iloc[0]["break_even_cost_bps"]) if len(be_match) else float("nan")

    summary = {
        "status": "success",
        "core_source": mu_meta,
        "method": {
            "intraday_gross": "Close_t / Open_t",
            "buy_hold_gross": "AdjClose_t / AdjClose_t-1",
            "overnight_gross": "buy_hold_gross / intraday_gross",
            "identity_max_abs_error": identity_error,
            "transaction_cost_interpretation": "total round-trip drag per nightly close/open cycle",
        },
        "core_1990_latest": {
            "overnight": core_over,
            "intraday": core_intra,
            "buy_and_hold": core_hold,
            "break_even_round_trip_cost_bps": core_break_even,
        },
        "out_of_sample_2010_latest": {"overnight": oos_over},
        "recent_2021_latest": {"overnight": recent_over, "intraday": recent_intra},
        "year_block_bootstrap": bootstrap,
        "concentration": concentration_df.to_dict("records"),
        "latest_stooq_source": source_metadata.get("MU_stooq"),
        "failures": failures,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "data_sources.json").write_text(json.dumps(source_metadata, indent=2, default=str), encoding="utf-8")

    report = f"""# Micron close-to-open backtest

## Core replication

- Data: commit-pinned Yahoo-format daily CSV
- Raw coverage: {mu_meta['first_date']} through {mu_meta['last_date']}
- Main valid test: {core_over.get('start')} through {core_over.get('end')} ({core_over.get('sessions', 0):,} sessions)
- Identity check error: {identity_error:.3e}
- Close → next open: **{core_over.get('wealth_multiple', float('nan')):,.3g}× wealth**, CAGR **{pct(core_over.get('cagr', float('nan')))}**
- Open → close: **{core_intra.get('wealth_multiple', float('nan')):,.3g}× wealth**, CAGR **{pct(core_intra.get('cagr', float('nan')))}**
- Buy and hold: **{core_hold.get('wealth_multiple', float('nan')):,.3g}× wealth**, CAGR **{pct(core_hold.get('cagr', float('nan')))}**
- Historical break-even total round-trip drag: **{core_break_even:.2f} bps/night**

## Persistence

- 2010–latest overnight CAGR: **{pct(oos_over.get('cagr', float('nan')))}**
- 2021–latest overnight CAGR: **{pct(recent_over.get('cagr', float('nan')))}**
- 2021–latest intraday CAGR: **{pct(recent_intra.get('cagr', float('nan')))}**
- Positive complete-year rate for overnight minus intraday: **{bootstrap.get('positive_year_rate', float('nan')):.1%}**
- Year-block bootstrap 95% interval for annual log advantage: **[{bootstrap.get('bootstrap_95pct_low', float('nan')):.3f}, {bootstrap.get('bootstrap_95pct_high', float('nan')):.3f}]**

## What the test does not assume away

The CSV outputs show 0–20 bps cost sensitivity, maximum drawdown, best-night concentration,
decade splits, rolling five-year results, and same-source controls. Taxes and size-dependent
auction market impact are not modeled, so the frictionless wealth number is not an executable
promise.

## Current extension

Stooq was attempted as a separate OHLC-only extension through the newest available session.
It is never merged with the adjusted-close replication because its feed excludes dividends.
See `data_sources.json`, `window_metrics.csv`, and `cost_stress.csv` for whether that pull
succeeded and its exact coverage.
"""
    (out / "REPORT.md").write_text(report, encoding="utf-8")

    print("BACKTEST_SUMMARY_JSON_START")
    print(json.dumps(summary, indent=2, default=str))
    print("BACKTEST_SUMMARY_JSON_END")


if __name__ == "__main__":
    main()
