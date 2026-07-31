# TerraVision Vision Service

Standalone computer-vision service for TerraVision.

## Current version

`0.2.0`

## Current mode

- FastAPI
- CPU only
- Mock detector
- Stable health and version endpoints

## Endpoints

- `GET /health`
- `GET /version`

## Local setup

```bash
cp .env.example .env

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

uvicorn app.main:app \
  --host 0.0.0.0 \
  --port 8001 \
  --reload
