"""Market analysis logic for signal generation."""

from app.models.market_model import MarketSnapshot
from app.models.signal_model import TradeSignal


BULLISH = "BULLISH"
BEARISH = "BEARISH"
NEUTRAL = "NEUTRAL"


def analyze_market_data(snapshot: MarketSnapshot) -> TradeSignal:
    """Infer directional bias from simple price/OI movement rules."""
    price_change = snapshot.close_price - snapshot.previous_close
    oi_change = snapshot.open_interest - snapshot.previous_open_interest

    if price_change > 0 and oi_change > 0:
        return TradeSignal(bias=BULLISH, price_change=price_change, oi_change=oi_change)

    if price_change < 0 and oi_change > 0:
        return TradeSignal(bias=BEARISH, price_change=price_change, oi_change=oi_change)

    return TradeSignal(bias=NEUTRAL, price_change=price_change, oi_change=oi_change)
