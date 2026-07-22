#!/usr/bin/env bash
# Azure App Service (Linux, Python) startup command.
# Set this as the "Startup Command" in the App Service configuration:
#     startup.sh
# (or paste the gunicorn line below directly into the Startup Command box).
#
# App Service provides $PORT; gunicorn binds to it. UvicornWorker runs the
# FastAPI ASGI app. 2 workers is a safe default for the B1/B2 tiers.
gunicorn app.main:app \
    --worker-class uvicorn.workers.UvicornWorker \
    --workers 2 \
    --timeout 120 \
    --bind 0.0.0.0:${PORT:-8000}
