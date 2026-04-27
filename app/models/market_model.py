"""Data models for market input."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MarketSnapshot:
    symbol: str
    open_price: float
    high_price: float
    low_price: float
    close_price: float
    previous_close: float
    open_interest: int
    previous_open_interest: int
    volume: int
