# Trading Decision Engine (MVP)

A minimal, production-like Flask backend for generating trading decisions using a clean, modular architecture.

## What this project does

The engine exposes one API endpoint:

- `GET /run-engine`

Execution flow:

1. `data_service` fetches market data (mock OHLC, OI, volume).
2. `analysis_service` applies basic signal rules.
3. `decision_service` maps signal to trade action.

Sample response:

```json
{
  "symbol": "NIFTY",
  "bias": "BULLISH",
  "action": "BUY_CALL",
  "confidence": 0.75
}
```

## Project structure

```text
project_root/
├── app/
│   ├── main.py
│   ├── routes.py
│   ├── services/
│   │   ├── data_service.py
│   │   ├── analysis_service.py
│   │   └── decision_service.py
│   ├── models/
│   │   ├── market_model.py
│   │   └── signal_model.py
│   └── utils/
│       ├── logger.py
│       └── config.py
├── tests/
│   └── test_api.py
├── requirements.txt
└── README.md
```

## How to run

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Run API server

```bash
python -m app.main
```

The API will start on `http://127.0.0.1:5000`.

### 3) Call the engine endpoint

```bash
curl "http://127.0.0.1:5000/run-engine?symbol=NIFTY"
```

## Run tests

```bash
pytest
```

## Future upgrade ideas

- Replace mock market data with live broker feeds (e.g., Dhan, Zerodha, Fyers).
- Add richer SOP logic (multi-timeframe checks, risk filters, position sizing).
- Add persistent storage for signals, decisions, and performance tracking.
- Add AI-assisted signal validation and anomaly detection.
- Add a dashboard/observability layer for monitoring and alerting.
