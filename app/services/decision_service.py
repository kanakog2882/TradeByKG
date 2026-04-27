"""Decision layer converting signals into actions."""

from app.models.signal_model import TradeDecision, TradeSignal

ACTION_BUY_CALL = "BUY_CALL"
ACTION_BUY_PUT = "BUY_PUT"
ACTION_NO_TRADE = "NO_TRADE"


def generate_trade_decision(signal: TradeSignal) -> TradeDecision:
    """Map bias to action with a simple confidence score."""
    if signal.bias == "BULLISH":
        return TradeDecision(action=ACTION_BUY_CALL, confidence=0.75)

    if signal.bias == "BEARISH":
        return TradeDecision(action=ACTION_BUY_PUT, confidence=0.75)

    return TradeDecision(action=ACTION_NO_TRADE, confidence=0.40)
