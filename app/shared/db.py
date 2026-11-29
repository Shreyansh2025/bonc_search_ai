import os

from sqlalchemy import MetaData, Table, create_engine, inspect, text
from sqlalchemy.engine import URL, Engine

from app.shared.logger import logger

_engine: Engine | None = None
metadata = MetaData()

# Optional brochure-extracted Products table reflected at connect time when present.
# B2B company and B2B product search query BONC's live tables via raw SQL and do not
# require BrochureIQ or legacy CSV import tables.
products: Table | None = None


def build_engine_url() -> str | URL:
    """Builds the SQLAlchemy engine target from env vars.

    Which environment to connect to is picked by APP_ENV (defaults to
    "local" if not set) — set it to "local", "staging", or "production" and
    this looks for connection-string vars suffixed with that name, e.g.
    APP_ENV=production picks up SQL_SERVER_ODBC_CONNECT_PRODUCTION.

    For each environment, two ways to configure it, checked in order:

    1. SQL_SERVER_ODBC_CONNECT_<ENV> — a raw ODBC connection string, exactly
       what you'd put in any other ODBC-based tool. Recommended because server
       names with backslashes work without URL-encoding.

    2. SQL_SERVER_CONNECTION_STRING_<ENV> — a full SQLAlchemy URL
       (mssql+pyodbc://...).

    For backward compatibility, if neither suffixed variable is set for the
    active environment, falls back to unsuffixed SQL_SERVER_ODBC_CONNECT or
    SQL_SERVER_CONNECTION_STRING.
    """
    env = os.getenv("APP_ENV", "local").strip().lower()
    suffix = env.upper()

    odbc_str = os.getenv(f"SQL_SERVER_ODBC_CONNECT_{suffix}") or os.getenv("SQL_SERVER_ODBC_CONNECT")
    if odbc_str:
        logger.info(f"SQL Server target: {env} (ODBC connection string)")
        return URL.create("mssql+pyodbc", query={"odbc_connect": odbc_str})

    conn_str = os.getenv(f"SQL_SERVER_CONNECTION_STRING_{suffix}") or os.getenv("SQL_SERVER_CONNECTION_STRING")
    if conn_str:
        logger.info(f"SQL Server target: {env} (SQLAlchemy URL)")
        return conn_str

    logger.error(
        f"No connection string found for APP_ENV={env}. Expected "
        f"SQL_SERVER_ODBC_CONNECT_{suffix} or SQL_SERVER_CONNECTION_STRING_{suffix} "
        f"(or the unsuffixed fallback) in .env"
    )
    raise RuntimeError(f"No SQL Server connection string configured for APP_ENV={env}")


def connect_sql_server() -> None:
    """Connects to SQL Server, validates connectivity, and optionally reflects
    the local Products table if present. Call once at startup."""
    global _engine, products

    if _engine is not None:
        return

    url = build_engine_url()

    try:
        _engine = create_engine(
            url,
            pool_pre_ping=True,
            future=True,
            # Connection pool limits — prevents unbounded connections under load.
            pool_size=5,       # Persistent connections kept open at all times
            max_overflow=10,   # Extra connections allowed during traffic bursts
            pool_timeout=30,   # Seconds to wait for a connection before error
            pool_recycle=1800, # Recycle connections every 30 min (avoids stale)
        )
        with _engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            if inspect(conn).has_table("Products"):
                metadata.reflect(bind=conn, only=["Products"])
                products = metadata.tables["Products"]
            else:
                products = None
                logger.info(
                    "Optional table 'Products' not found; local product index will stay empty"
                )
        logger.info("SQL Server connected")
    except Exception as err:
        logger.error(f"SQL Server connection error: {err}")
        _engine = None
        products = None
        raise


def get_engine() -> Engine:
    if _engine is None:
        raise RuntimeError("SQL Server is not connected yet")
    return _engine


def products_table() -> Table | None:
    """Return the reflected local Products table, or None if absent in the DB."""
    if _engine is None:
        raise RuntimeError("SQL Server is not connected yet")
    return products
