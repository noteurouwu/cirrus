# Cirrus

An asynchronous quantitative trading scanner and execution simulator for **Kalshi daily high-temperature markets** across seven U.S. NWS stations (`NYC`, `CHI`, `MIA`, `AUS`, `DEN`, `PHX`, `LAX`). The engine ingests multi-model meteorological ensembles and live orderbook depth to identify mispriced temperature brackets, size positions via fractional Kelly, and manage exits through multi-layer stop-loss and take-profit controls.

---

## System Architecture

```text
Open-Meteo APIs (GFS + ECMWF Ensembles, 3km HRRR) ──┐
                                                     ├──▶ Station Bias & MAE Calibration
Kalshi REST API (Live Orderbook Depth & Markets) ────┘               │
                                                                     ▼
Atomic JSON Vault & JSONL Telemetry ◀── Execution Simulator ◀── Edge, Vetoes & Kelly Sizing
