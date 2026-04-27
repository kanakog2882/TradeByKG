"""Data models for analysis and decision outputs."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TradeSignal:
    bias: str
    price_change: float
    oi_change: int


@dataclass(frozen=True)
class TradeDecision:
    action: str
    confidence: float
