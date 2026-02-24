# FedMAML Final

Production-style Federated Learning demo: FedAvg vs FedMAML with optional DP and secure aggregation.

## Quickstart (local, no Docker)
1. Create venv and install deps:
   ```bash
   python -m venv .venv && .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Start server (terminal 1):
   ```bash
   uvicorn app.server:app --host 0.0.0.0 --port 8000
   ```
3. Start clients (separate terminals):
   ```bash
   set CLIENT_ID=1 && set CLIENT_PORT=8001 && set SERVER_URL=http://localhost:8000 && uvicorn app.client:app --host 0.0.0.0 --port 8001
   set CLIENT_ID=2 && set CLIENT_PORT=8002 && set SERVER_URL=http://localhost:8000 && uvicorn app.client:app --host 0.0.0.0 --port 8002
   ```
4. Trigger a round:
   ```bash
   curl -X POST http://localhost:8000/start_round
   ```
5. Server API docs: http://localhost:8000/docs

## Quickstart (Docker Compose)
1. Build and run:
   ```bash
   docker compose up --build
   ```
2. Open server API: http://localhost:8000/docs

## Configuration
- Config file: `config.yaml` (loaded relative to repo root).
- Environment variables:
  - `CLIENT_ID` (default: `1`)
  - `CLIENT_PORT` (default: `8000` when using Docker; set explicitly for local multi-client)
  - `SERVER_URL` (default: `http://localhost:8000` for local; Docker Compose uses service DNS)
  - `DATA_DIR` (default: `./data`) root folder for datasets

Notes:
- Server coordinates rounds and calls clients' `/train_round`.
- Clients register on startup.
- Config: `config.yaml`.

