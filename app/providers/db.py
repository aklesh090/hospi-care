"""Database provider abstraction supporting SQLite (dev) and Postgres (deploy)."""

from contextlib import contextmanager
from pathlib import Path
import threading
from typing import Iterator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from app.config import BASE_DIR, get_settings

Base = declarative_base()
_ENGINE_CACHE: dict[str, Engine] = {}
_ENGINE_LOCK = threading.Lock()
_WAL_INITIALIZED: set[str] = set()

_MIGRATION_COLUMNS: dict[str, list[tuple[str, str]]] = {
    "patients": [("age", "INTEGER")],
    "handoffs": [
        ("patient_name", "VARCHAR(120)"),
        ("patient_age", "INTEGER"),
        ("patient_phone", "VARCHAR(20)"),
        ("switch_reason", "VARCHAR(255)"),
        ("problem_summary", "TEXT"),
    ],
}


def ensure_schema_columns(engine: Engine) -> None:
    """Safely add any newly introduced columns to existing SQLite tables."""
    if not str(engine.url).startswith("sqlite"):
        return
    with engine.begin() as conn:
        for table, cols in _MIGRATION_COLUMNS.items():
            exists = conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='table' AND name=:tbl"),
                {"tbl": table},
            ).fetchone()
            if not exists:
                continue
            existing_cols = {
                row[1]
                for row in conn.execute(text(f"PRAGMA table_info({table})")).fetchall()
            }
            for col_name, col_type in cols:
                if col_name not in existing_cols:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_type}"))


def init_db(engine: Engine) -> None:
    """Create tables and ensure schema columns exist."""
    Base.metadata.create_all(bind=engine)
    ensure_schema_columns(engine)


def _normalize_db_url(database_url: str | None = None) -> str:
    url = (database_url or get_settings().database_url).strip()
    if url.startswith("sqlite:///./"):
        rel = url[len("sqlite:///./"):]
        return f"sqlite:///{(BASE_DIR / rel).as_posix()}"
    return url


def create_db_engine(database_url: str | None = None) -> Engine:
    """Return a SQLAlchemy engine configured for SQLite or Postgres (cached for file/remote URLs)."""
    url = _normalize_db_url(database_url)
    is_memory = url.startswith("sqlite") and ":memory:" in url
    if not is_memory:
        with _ENGINE_LOCK:
            cached = _ENGINE_CACHE.get(url)
            if cached is not None:
                return cached

    connect_args: dict[str, object] = {}
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        connect_args["timeout"] = 15.0

    engine = create_engine(url, connect_args=connect_args, pool_pre_ping=True)

    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record, _url=url, _is_mem=is_memory):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            if not _is_mem:
                cursor.execute("PRAGMA busy_timeout=15000")
                if _url not in _WAL_INITIALIZED:
                    cursor.execute("PRAGMA journal_mode=WAL")
                    _WAL_INITIALIZED.add(_url)
            cursor.close()

    if not is_memory:
        with _ENGINE_LOCK:
            existing = _ENGINE_CACHE.get(url)
            if existing is not None:
                engine.dispose()
                return existing
            _ENGINE_CACHE[url] = engine
    return engine


def dispose_db_engine(database_url: str | None = None) -> None:
    """Dispose and evict a cached SQLAlchemy engine (useful before deleting temp/report DB files)."""
    url = _normalize_db_url(database_url)
    with _ENGINE_LOCK:
        engine = _ENGINE_CACHE.pop(url, None)
        _WAL_INITIALIZED.discard(url)
    if engine is not None:
        engine.dispose()


def get_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    """Build a sessionmaker bound to the configured database engine."""
    engine = create_db_engine(database_url)
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)


@contextmanager
def db_session(session_factory: sessionmaker[Session]) -> Iterator[Session]:
    """Provide a transactional scope around a series of operations."""
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
