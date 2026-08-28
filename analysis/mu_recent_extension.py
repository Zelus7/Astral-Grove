#!/usr/bin/env python3
"""Extend the pinned MU backtest with recent Yahoo data via yfinance.

This script is deliberately separate from the pinned core replication. It reads
MU_pinned_raw.csv produced by mu_overnight_static.py, downloads only the missing
recent period, merges by date, and recomputes the same return identity.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

TRADING_DAYS = 252
VIRAL_WEALTH_MULTIPLE = 1_383_304.42


def normalize_yf(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        # yfinance can return (field, ticker) or (ticker, field).
        fields = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
        if any(str(x) in fields for x in out.columns.get_level_values(0)):
            out.columns = [str(x[0]) for x in out.columns]
        else:
            out.columns = [str(x[-1]) for x in out.columns]
    out = out.reset_index()
    date_col = "Date" if "Date" in out.columns else out.columns[0]
    out = out.rename(columns={date_col: "Date"})
    out["Date"] = pd.to_datetime(out["Date"], utc=True, errors="coerce").dt.tz_convert(None).dt.normalize()
    for col in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if "Adj Close" not in out.columns:
        raise RuntimeError(f"yfinance result lacks Adj Close: {list(out.columns)}")
    out = out.dropna(subset=["Date", "Open", "Close", "Adj Close"])
    return out[["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]].copy()


def decompose(df: pd.DataFrame) -> pd.DataFrame:
    work = df.sort_values("Date").drop_duplicates("Date", keep="last").copy()
    work["Prior Adj Close"] = work["Adj Close"].shift(1)
    valid = work[["Open", "Close", "Adj Close", "Prior Adj Close"]].gt(0).all(axis=1)
    work = work.loc[valid].copy()
    work["Intraday Gross"] = work["Close"] / work["Open"]
    work["Buy Hold Gross"] = work["Adj Close"] / work["Prior Adj Close"]
    work["Overnight Gross"] = work["Buy Hold Gross"] / work["Intraday Gross"]
    valid = np.isfinite(work[["Intraday Gross", "Buy Hold Gross", "Overnight Gross"]]).all(axis=1)
    valid &= work[["Intraday Gross", "Buy Hold Gross", "Overnight Gross"]].gt(0).all(axis=1)
    work = work.loc[valid].copy()
    work["Identity Error"] = (
        work["Overnight Gross"] * work["Intraday Gross"] - work["Buy Hold Gross"]
    ).abs()
    return work.reset_index(drop=True)


def max_drawdown(gross: pd.Series) -> float:
    wealth = gross.cumprod()
    return float((wealth / wealth.cummax() - 1.0).min())


def metrics(df: pd.DataFrame, start: str, label: str) -> list[dict]:
    sample = df.loc[df["Date"].ge(pd.Timestamp(start))].copy()
    rows = []
    years = max(
        (sample["Date"].iloc[-1] - sample["Date"].iloc[0]).days / 365.2425,
        len(sample) / TRADING_DAYS,
    )
    for col, strategy in [
        ("Overnight Gross", "Close → next open"),
        ("Intraday Gross", "Open → close"),
        ("Buy Hold Gross", "Buy and hold"),
    ]:
        gross = sample[col].astype(float)
        logs = np.log(gross)
        wealth = float(np.exp(logs.sum()))
        rows.append(
            {
                "window": label,
                "strategy": strategy,
                "start": str(sample["Date"].iloc[0].date()),
                "end": str(sample["Date"].iloc[-1].date()),
                "sessions": int(len(sample)),
                "years": float(years),
                "wealth_multiple": wealth,
                "total_return_pct": (wealth - 1.0) * 100.0,
                "cagr": float(np.exp(logs.sum() / years) - 1.0),
                "max_drawdown": max_drawdown(gross),
                "mean_session_return": float((gross - 1.0).mean()),
                "median_session_return": float((gross - 1.0).median()),
            }
        )
    return rows


def costs(df: pd.DataFrame, start: str, label: str) -> list[dict]:
    sample = df.loc[df["Date"].ge(pd.Timestamp(start))].copy()
    gross = sample["Overnight Gross"].astype(float)
    years = max(
        (sample["Date"].iloc[-1] - sample["Date"].iloc[0]).days / 365.2425,
        len(sample) / TRADING_DAYS,
    )
    rows = []
    for bps in [0, 1, 2, 3, 5, 10, 15, 20]:
        net = gross * (1.0 - bps / 10_000.0)
        logs = np.log(net)
        rows.append(
            {
                "window": label,
                "round_trip_cost_bps": bps,
                "wealth_multiple": float(np.exp(logs.sum())),
                "cagr": float(np.exp(logs.sum() / years) - 1.0),
                "max_drawdown": max_drawdown(net),
            }
        )
    break_even = (1.0 - math.exp(-float(np.log(gross).mean()))) * 10_000.0
    rows.append(
        {
            "window": label,
            "round_trip_cost_bps": "break-even",
            "wealth_multiple": 1.0,
            "cagr": 0.0,
            "max_drawdown": None,
            "break_even_cost_bps": break_even,
        }
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/mu_overnight_backtest")
    args = parser.parse_args()
    out = Path(args.output)
    pinned_path = out / "MU_pinned_raw.csv"
    if not pinned_path.exists():
        raise FileNotFoundError(pinned_path)

    pinned = pd.read_csv(pinned_path, parse_dates=["Date"])
    pinned["Date"] = pd.to_datetime(pinned["Date"]).dt.normalize()
    last_pinned = pd.Timestamp(pinned["Date"].max())
    download_start = (last_pinned - pd.Timedelta(days=10)).strftime("%Y-%m-%d")

    recent_raw = yf.download(
        "MU",
        start=download_start,
        end="2026-08-29",
        interval="1d",
        auto_adjust=False,
        actions=False,
        repair=True,
        progress=False,
        threads=False,
        timeout=60,
    )
    if recent_raw is None or recent_raw.empty:
        raise RuntimeError("yfinance returned no MU rows")
    recent = normalize_yf(recent_raw)
    recent.to_csv(out / "MU_yfinance_recent.csv", index=False)

    combined = pd.concat([pinned, recent], ignore_index=True, sort=False)
    for col in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        combined[col] = pd.to_numeric(combined[col], errors="coerce")
    combined = combined.dropna(subset=["Date", "Open", "Close", "Adj Close"])
    combined = combined.sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
    combined.to_csv(out / "MU_combined_through_2026.csv", index=False)

    dec = decompose(combined)
    identity_error = float(dec["Identity Error"].max())
    if identity_error > 1e-10:
        raise RuntimeError(f"return identity failed: {identity_error}")

    windows = [
        ("1990-current", "1990-01-01"),
        ("2010-current", "2010-01-01"),
        ("2020-current", "2020-01-01"),
        ("2021-current", "2021-01-01"),
        ("2024-current", "2024-01-01"),
        ("post-pinned", (last_pinned + pd.Timedelta(days=1)).strftime("%Y-%m-%d")),
    ]
    metric_rows = []
    cost_rows = []
    for label, start in windows:
        sample = dec.loc[dec["Date"].ge(pd.Timestamp(start))]
        if len(sample) < 2:
            continue
        metric_rows.extend(metrics(dec, start, label))
        cost_rows.extend(costs(dec, start, label))

    metric_df = pd.DataFrame(metric_rows)
    cost_df = pd.DataFrame(cost_rows)
    metric_df.to_csv(out / "current_extension_metrics.csv", index=False)
    cost_df.to_csv(out / "current_extension_costs.csv", index=False)

    def pick(window: str, strategy: str) -> dict:
        match = metric_df.loc[
            metric_df["window"].eq(window) & metric_df["strategy"].eq(strategy)
        ]
        return match.iloc[0].to_dict() if len(match) else {}

    core_over = pick("1990-current", "Close → next open")
    core_intra = pick("1990-current", "Open → close")
    core_hold = pick("1990-current", "Buy and hold")
    post_over = pick("post-pinned", "Close → next open")
    post_intra = pick("post-pinned", "Open → close")
    post_hold = pick("post-pinned", "Buy and hold")
    recent_over = pick("2021-current", "Close → next open")
    recent_intra = pick("2021-current", "Open → close")
    recent_hold = pick("2021-current", "Buy and hold")

    be = cost_df.loc[
        cost_df["window"].eq("1990-current")
        & cost_df["round_trip_cost_bps"].astype(str).eq("break-even")
    ]
    break_even = float(be.iloc[0]["break_even_cost_bps"]) if len(be) else float("nan")

    summary = {
        "status": "success",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "pinned_last_date": str(last_pinned.date()),
        "recent_first_date": str(recent["Date"].min().date()),
        "recent_last_date": str(recent["Date"].max().date()),
        "combined_first_date": str(combined["Date"].min().date()),
        "combined_last_date": str(combined["Date"].max().date()),
        "combined_rows": int(len(combined)),
        "identity_max_abs_error": identity_error,
        "full_1990_current": {
            "overnight": core_over,
            "intraday": core_intra,
            "buy_and_hold": core_hold,
            "break_even_round_trip_cost_bps": break_even,
            "viral_claim_wealth_multiple": VIRAL_WEALTH_MULTIPLE,
            "replicated_divided_by_viral": (
                float(core_over.get("wealth_multiple", float("nan"))) / VIRAL_WEALTH_MULTIPLE
            ),
        },
        "post_pinned_period": {
            "overnight": post_over,
            "intraday": post_intra,
            "buy_and_hold": post_hold,
        },
        "2021_current": {
            "overnight": recent_over,
            "intraday": recent_intra,
            "buy_and_hold": recent_hold,
        },
    }
    (out / "current_extension_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print("CURRENT_EXTENSION_JSON_START")
    print(json.dumps(summary, indent=2, default=str))
    print("CURRENT_EXTENSION_JSON_END")


if __name__ == "__main__":
    main()
