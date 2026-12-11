"""Shared fixtures; market-data tests load a reduced slice once per session and are skipped without API keys."""
import os

import pandas as pd
import pytest
from dotenv import load_dotenv

load_dotenv()


def pytest_configure(config):
    config.addinivalue_line("markers", "market_data: tests that need the market-data API keys")


@pytest.fixture(scope="session")
def btc_slice(request) -> pd.Series:
    if not (os.environ.get("DATALOADER_API_KEY") and os.environ.get("MASSIVE_API_KEY")):
        pytest.skip("DATALOADER_API_KEY / MASSIVE_API_KEY not set")
    from data.data_loader import load_btc_returns
    returns, _ = load_btc_returns("2023-01-01", "2023-12-31", use_cache=True)
    return returns


@pytest.fixture(scope="session")
def vix_slice(request) -> pd.Series:
    from data.data_loader import load_vix_highs
    high, _ = load_vix_highs("2023-01-01", "2023-12-31", use_cache=True)
    return high
