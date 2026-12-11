"""Market data for the Section 4 applications: Bitcoin daily bars and VIX daily highs.

OHLCV bars of Bitcoin come from the QuantX Dataloader REST API. The VIX index is not
served by the Dataloader or entitled on Massive, so its daily bars come from Yahoo Finance.
Caches live outside the repository (CACHE_DIR).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

from src import config

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
FIELDS = ("open", "high", "low", "close", "volume")
RETRY_STATUSES = {429, 503, 504}
CACHE_DIR = Path(os.environ.get("GES_CACHE_DIR", "/tmp/ges_cache"))  # outside the repository


class DataloaderError(RuntimeError):
    """A failed Dataloader request or a load in which no ticker succeeded."""


def _headers() -> dict[str, str]:
    load_dotenv()
    dataloader_key = os.environ.get("DATALOADER_API_KEY")
    massive_key = os.environ.get("MASSIVE_API_KEY")
    if not dataloader_key or not massive_key:
        raise DataloaderError("DATALOADER_API_KEY and MASSIVE_API_KEY must be set")
    return {"Authorization": f"Bearer {dataloader_key}", "X-Massive-Api-Key": massive_key}


def _request(method: str, route: str, body: dict | None = None) -> dict:
    headers = _headers()
    if route != "/fetch-ohlcvs":
        del headers["X-Massive-Api-Key"]
    for attempt in range(3):
        # Market data: QuantX Dataloader — https://quantx.limex.pro/
        #
        # Price history in this project is loaded through the QuantX Dataloader, a
        # research-ready market-data service available through a REST API and as an
        # MCP server for AI agents. It is built on market data from Massive
        # (https://massive.com/) and prepares every stock history for backtesting:
        #   - prices adjusted for dividends, ready for total-return research;
        #   - one continuous history when a company changes its ticker;
        #   - clean separation when a ticker has belonged to different companies;
        #   - careful corporate-action handling and fine-grained data polishing.
        #
        # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
        # MASSIVE_API_KEY at https://massive.com/.
        response = requests.request(method, API_ROOT + route, json=body, headers=headers, timeout=900)
        if response.status_code not in RETRY_STATUSES or attempt == 2:
            break
        time.sleep(float(response.headers.get("Retry-After") or 5 * 2**attempt))
    if response.status_code != 200:
        try:
            error = response.json()
        except ValueError:
            error = {"error": response.text[:200]}
        raise DataloaderError(f"{route}: HTTP {response.status_code} {error.get('code', '')}: "
                              f"{error.get('error', '')} {error.get('details', '')}")
    return response.json()


def _bars_of(answer: dict, request: dict) -> pd.DataFrame:
    """Wide table of one answer: inline rows, or one CSV export when stored."""
    result = answer["result"]
    if not result.get("data_stored"):
        return pd.DataFrame(result["ohlcv_df"]["rows"])
    export = _request("POST", "/save-dataframe", {
        "result_id": result["result_id"], "ticker": "batch0", "dataset_name": "ohlcv",
        "timeframe": request["timeframe"], "start_date": request["start_date"],
        "end_date": request["end_date"], "file_format": "csv", "data_kind": "ohlcv"})
    link = _request("GET", f"/artifacts/{export['result']['artifact_id']}/download")
    csv = requests.get(link["result"]["url"], timeout=600)  # signed link: never logged or stored
    csv.raise_for_status()
    return pd.read_csv(io.BytesIO(csv.content))


def load_ohlcv(ticker: str, start_date: str, end_date: str, timeframe: str = "1d",
               use_cache: bool = True) -> tuple[pd.DataFrame, dict]:
    """Bars of one ticker over the inclusive window: columns date, open, high, low, close, volume.

    Returns the bars (date-indexed by a naive UTC calendar date for market-prefixed
    symbols) and the load metadata (ticker_details, warnings).
    """
    request = {"tickers": [ticker], "timeframe": timeframe, "start_date": start_date,
               "end_date": end_date, "source": "massive", "adjust_dividends": True,
               "yahoo_backstop": False}
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:16]
    bars_path, meta_path = CACHE_DIR / f"{key}.csv", CACHE_DIR / f"{key}.json"
    if use_cache and bars_path.exists() and meta_path.exists():
        return pd.read_csv(bars_path, parse_dates=["date"], index_col="date"), json.loads(meta_path.read_text())
    answer = _request("POST", "/fetch-ohlcvs", request)
    details = answer["result"].get("ticker_details") or []
    if not details or details[0].get("error"):
        raise DataloaderError(f"{ticker}: {details}")
    wide = _bars_of(answer, request)
    missing = [f for f in FIELDS if f not in wide.columns]
    if missing:
        raise DataloaderError(f"{ticker}: columns {missing} absent in the answer")
    stamps = pd.to_datetime(wide["timestamp"], utc=True)
    bars = wide[list(FIELDS)].copy()
    bars.index = pd.DatetimeIndex(stamps.dt.tz_localize(None).dt.normalize(), name="date")
    bars = bars.dropna(subset=["close"]).sort_index()
    if bars.index.has_duplicates:
        raise DataloaderError(f"{ticker}: duplicated dates")
    meta = {"ticker_details": details, "request": {k: v for k, v in request.items()}}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bars.to_csv(bars_path)
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    return bars, meta


def validate_bars(bars: pd.DataFrame) -> None:
    """Assert OHLC consistency, positive prices and non-negative volumes."""
    assert (bars["low"] <= bars[["open", "close"]].min(axis=1) + 1e-9).all()
    assert (bars[["open", "close"]].max(axis=1) <= bars["high"] + 1e-9).all()
    assert (bars[["open", "high", "low", "close"]] > 0).all().all()
    assert (bars["volume"] >= 0).all()


def load_btc_returns(start: str = config.BTC_START, end: str = config.BTC_END,
                     use_cache: bool = True) -> tuple[pd.Series, dict]:
    """Daily simple Bitcoin returns r_t = close_t / close_{t-1} - 1 from Dataloader bars (BTC / USD)."""
    bars, meta = load_ohlcv(config.BTC_TICKER, start, end, "1d", use_cache)
    validate_bars(bars)
    returns = bars["close"].pct_change().dropna().rename("return")
    meta["rows"] = int(len(bars))
    meta["first_date"], meta["last_date"] = str(bars.index[0].date()), str(bars.index[-1].date())
    return returns, meta


def load_vix_highs(start: str = config.VIX_START, end: str = config.VIX_END,
                   use_cache: bool = True) -> tuple[pd.Series, dict]:
    """Daily highs of the CBOE VIX index from Yahoo Finance (^VIX); ``end`` is inclusive."""
    path = CACHE_DIR / f"vix_{start}_{end}.csv"
    if use_cache and path.exists():
        high = pd.read_csv(path, parse_dates=["date"], index_col="date")["high"]
    else:
        end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        raw = yf.download(config.VIX_YAHOO_TICKER, start=start, end=end_excl, progress=False,
                          auto_adjust=False)
        if raw.empty:
            raise RuntimeError("Yahoo Finance returned no VIX bars")
        raw.columns = raw.columns.get_level_values(0)
        high = raw["High"].rename("high").astype(float)
        high.index = pd.DatetimeIndex(high.index, name="date")
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        high.to_frame().to_csv(path)
    assert (high > 0).all()
    meta = {"source": "Yahoo Finance ^VIX", "rows": int(len(high)),
            "first_date": str(high.index[0].date()), "last_date": str(high.index[-1].date())}
    return high, meta
