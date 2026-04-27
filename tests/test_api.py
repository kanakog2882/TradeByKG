from app.main import create_app


def test_run_engine_returns_trade_decision():
    app = create_app()
    client = app.test_client()

    response = client.get("/run-engine?symbol=NIFTY")

    assert response.status_code == 200
    payload = response.get_json()

    assert payload["symbol"] == "NIFTY"
    assert payload["bias"] in {"BULLISH", "BEARISH", "NEUTRAL"}
    assert payload["action"] in {"BUY_CALL", "BUY_PUT", "NO_TRADE"}
    assert isinstance(payload["confidence"], float)
