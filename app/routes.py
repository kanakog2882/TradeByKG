"""HTTP routes for the Trading Decision Engine API."""

from flask import Blueprint, jsonify, request

from app.services.analysis_service import analyze_market_data
from app.services.data_service import fetch_market_data
from app.services.decision_service import generate_trade_decision
from app.utils.logger import get_logger

api_bp = Blueprint("api", __name__)
logger = get_logger(__name__)


@api_bp.get("/run-engine")
def run_engine():
    """Execute full trading decision flow and return JSON output."""
    symbol = request.args.get("symbol", "NIFTY").upper()

    market_data = fetch_market_data(symbol)
    signal = analyze_market_data(market_data)
    decision = generate_trade_decision(signal)

    response = {
        "symbol": symbol,
        "bias": signal.bias,
        "action": decision.action,
        "confidence": decision.confidence,
    }

    logger.info("Engine response generated", extra={"response": response})
    return jsonify(response), 200
