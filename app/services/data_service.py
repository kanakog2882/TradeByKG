"""Data layer: currently returns mock market snapshots."""

from app.models.market_model import MarketSnapshot


def fetch_market_data(symbol: str) -> MarketSnapshot:
    """Return mock OHLC + OI + volume data for a given symbol.

    Replace this with a real broker/market data API integration later.
    """
    return MarketSnapshot(
        symbol=symbol,
        open_price=22450.0,
        high_price=22540.0,
        low_price=22390.0,
        close_price=22520.0,
        previous_close=22420.0,
        open_interest=10_500_000,
        previous_open_interest=10_250_000,
        volume=1_850_000,
    )
