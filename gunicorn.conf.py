"""Gunicorn configuration for the standalone Search AI service.

Launch with:
    gunicorn -c gunicorn.conf.py app.search_main:app
Or via:
    ./start.sh
"""
import os

worker_class = "uvicorn.workers.UvicornWorker"

# Single worker by default: each worker holds its own sentence-transformer
# model (~90MB+) and in-memory FAISS indexes. Scale WEB_CONCURRENCY only after
# checking available host RAM.
workers = int(os.getenv("WEB_CONCURRENCY", "1"))

_raw_port = os.getenv("PORT", "8002")
try:
    _port = int(_raw_port)
    if not 1 <= _port <= 65535:
        raise ValueError
except ValueError as exc:
    raise RuntimeError(f"Invalid PORT value for Search AI: {_raw_port}") from exc

# Default to loopback so Nginx or an internal caller fronts the service.
# Override HOST explicitly if binding to another interface is required.
_host = os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1"
bind = f"{_host}:{_port}"

timeout = int(os.getenv("GUNICORN_TIMEOUT", "120"))
keepalive = 5

accesslog = "-"
errorlog = "-"
loglevel = os.getenv("LOG_LEVEL", "info").lower()
proc_name = "bonc-search-ai"
