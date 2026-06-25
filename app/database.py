"""Phase 5 – Production Relational Database Layer.

database.py
-----------
Owns the SQLAlchemy engine, session factory, ORM model, and table-creation
helper.  Nothing outside this module should import ``engine`` or
``SessionLocal`` directly — consume them through ``get_db_session()`` or the
``init_db()`` startup hook.

PostgreSQL / SQLite selection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Set ``DATABASE_URL`` in your ``.env`` or environment to point at a PostgreSQL
instance::

    DATABASE_URL=postgresql+psycopg2://user:pass@host:5432/dbname

If the variable is absent the module falls back to a local SQLite file at
``<project_root>/calendar_events.db`` (or the path in ``SQLITE_FALLBACK_PATH``).
This keeps local development zero-config while production always hits Postgres.

Connection pool tuning
~~~~~~~~~~~~~~~~~~~~~~
* PostgreSQL: ``pool_size=10``, ``max_overflow=20``, ``pool_pre_ping=True``
  (pre-ping verifies the connection is alive before handing it to a thread —
  critical for surviving database restarts without application downtime).
* SQLite: pool is replaced with ``StaticPool`` and ``check_same_thread=False``
  so the same in-process connection can be shared safely across FastAPI's
  async worker threads without triggering SQLite's thread-safety guard.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

from sqlalchemy import (
    DateTime,
    String,
    create_engine,
    event,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    sessionmaker,
)
from sqlalchemy.pool import StaticPool

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Project-root resolution (mirrors agent.py / vector_service.py pattern)
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Database URL resolution
# ---------------------------------------------------------------------------

def _resolve_database_url() -> str:
    """Return the SQLAlchemy database URL from the environment.

    Priority:
    1. ``DATABASE_URL`` env-var — use as-is (PostgreSQL or any other dialect).
    2. ``SQLITE_FALLBACK_PATH`` env-var — wrap in ``sqlite:///`` prefix.
    3. Hard-coded local SQLite file next to the project root.
    """
    db_url = os.environ.get("DATABASE_URL", "").strip()
    if db_url:
        # Heroku / Render still emit ``postgres://`` (no +driver suffix).
        # SQLAlchemy 2.x dropped the bare ``postgres://`` scheme; fix it silently.
        if db_url.startswith("postgres://"):
            db_url = db_url.replace("postgres://", "postgresql+psycopg2://", 1)
            logger.debug("Rewrote legacy 'postgres://' scheme to 'postgresql+psycopg2://'.")
        return db_url

    fallback_path = os.environ.get("SQLITE_FALLBACK_PATH", "").strip()
    if fallback_path:
        return f"sqlite:///{fallback_path}"

    return f"sqlite:///{_PROJECT_ROOT / 'calendar_events.db'}"


DATABASE_URL: str = _resolve_database_url()

# ---------------------------------------------------------------------------
# Engine construction
# ---------------------------------------------------------------------------

def _build_engine(url: str) -> Engine:
    """Create a dialect-appropriate SQLAlchemy engine.

    SQLite and PostgreSQL need different pool strategies:
    - SQLite is a single-file, single-writer database.  ``StaticPool``
      keeps one persistent in-process connection and avoids the
      ``check_same_thread`` error when the same connection is reused
      across FastAPI worker coroutines.
    - PostgreSQL uses a real connection pool (``QueuePool`` is SQLAlchemy's
      default) with pre-ping enabled to recover from idle-connection drops.
    """
    is_sqlite = url.startswith("sqlite")

    if is_sqlite:
        logger.info("Calendar DB: SQLite fallback at %s", url)
        engine = create_engine(
            url,
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
            echo=False,
        )
        # Enable WAL mode so concurrent readers don't block the single writer.
        @event.listens_for(engine, "connect")
        def _set_sqlite_wal(dbapi_conn, _connection_record) -> None:  # noqa: ANN001
            dbapi_conn.execute("PRAGMA journal_mode=WAL;")
            dbapi_conn.execute("PRAGMA foreign_keys=ON;")

    else:
        logger.info("Calendar DB: PostgreSQL at %s", _redact_url(url))
        engine = create_engine(
            url,
            pool_size=10,
            max_overflow=20,
            pool_pre_ping=True,   # validates connections before use
            pool_recycle=1800,    # recycle connections after 30 min of idle
            echo=False,
        )

    return engine


def _redact_url(url: str) -> str:
    """Replace the password in a connection URL with '***' for safe logging."""
    try:
        from urllib.parse import urlparse, urlunparse
        parsed = urlparse(url)
        if parsed.password:
            redacted = parsed._replace(
                netloc=parsed.netloc.replace(f":{parsed.password}@", ":***@")
            )
            return urlunparse(redacted)
    except Exception:  # noqa: BLE001
        pass
    return url


engine: Engine = _build_engine(DATABASE_URL)

# ---------------------------------------------------------------------------
# Session factory
# ---------------------------------------------------------------------------

# ``autocommit=False``: every operation must be wrapped in an explicit
# transaction — forces intentional commit/rollback discipline.
# ``autoflush=False``:  prevents SQLAlchemy from silently flushing the
# pending queue before every query, giving us full control over the write
# boundary inside each request.
SessionLocal: sessionmaker[Session] = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,   # keep objects accessible after session.commit()
)

# ---------------------------------------------------------------------------
# ORM declarative base
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    """Project-wide SQLAlchemy declarative base."""


class CalendarEvent(Base):
    """Persistent representation of a calendar event.

    Column notes
    ~~~~~~~~~~~~
    ``id``         — caller-supplied string key (e.g. ``"evt-001"`` or a UUID).
                     Strings are used rather than auto-increment integers so the
                     tool response format is stable regardless of the DB dialect.
    ``start_time`` — stored as a naive ``DateTime`` in UTC.  The application
                     normalises all ISO-8601 inputs to timezone-naive UTC before
                     persisting and re-attaches the ``T`` separator on read-back
                     to maintain wire-format compatibility with the agent.
    """

    __tablename__ = "calendar_events"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, index=True)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    start_time: Mapped[object] = mapped_column(DateTime, nullable=False)
    end_time: Mapped[object] = mapped_column(DateTime, nullable=False)

    def to_dict(self) -> dict[str, str]:
        """Serialise the row to the wire format expected by the agent tools.

        The agent and its callers expect ISO-8601 strings without timezone info
        (e.g. ``"2025-06-24T10:00:00"``).  ``datetime.isoformat()`` produces
        exactly that when the stored datetime is timezone-naive.
        """
        return {
            "id": self.id,
            "title": self.title,
            "start_time": self.start_time.isoformat(),  # type: ignore[union-attr]
            "end_time": self.end_time.isoformat(),      # type: ignore[union-attr]
        }

    def __repr__(self) -> str:
        return (
            f"CalendarEvent(id={self.id!r}, title={self.title!r}, "
            f"start={self.start_time}, end={self.end_time})"
        )


# ---------------------------------------------------------------------------
# Table creation
# ---------------------------------------------------------------------------

def init_db() -> None:
    """Create all tables defined on ``Base`` if they do not already exist.

    Safe to call multiple times — ``checkfirst=True`` (SQLAlchemy's default
    for ``create_all``) skips tables that already exist.  Call this once from
    the FastAPI ``lifespan`` context manager before accepting requests.
    """
    logger.info("Running database table creation (create_all, checkfirst=True).")
    Base.metadata.create_all(bind=engine)
    logger.info("Database schema is up to date.")


# ---------------------------------------------------------------------------
# Session context manager
# ---------------------------------------------------------------------------

@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    """Yield a transactional database session and guarantee cleanup.

    Usage::

        with get_db_session() as session:
            events = session.query(CalendarEvent).all()

    The context manager commits on clean exit and rolls back + closes on any
    exception, so callers never need to manage the session lifecycle manually.
    """
    session: Session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Database seeding (optional — populates demo rows on a fresh SQLite install)
# ---------------------------------------------------------------------------

_SEED_EVENTS: list[dict] = [
    {
        "id": "evt-001",
        "title": "CS 101: Introduction to Algorithms",
        "start_time": "2025-06-24T10:00:00",
        "end_time": "2025-06-24T11:00:00",
    },
    {
        "id": "evt-002",
        "title": "Graduate Research Seminar",
        "start_time": "2025-06-24T14:00:00",
        "end_time": "2025-06-24T15:30:00",
    },
]


def seed_demo_events() -> None:
    """Insert the two demo events if the calendar_events table is empty.

    This preserves the behaviour of the old in-memory mock store on a fresh
    local install without touching production data.
    """
    from datetime import datetime  # local import to avoid top-level cost

    with get_db_session() as session:
        existing_count: int = session.execute(
            text("SELECT COUNT(*) FROM calendar_events")
        ).scalar_one()

        if existing_count > 0:
            logger.debug("Seed skipped — calendar_events table already has rows.")
            return

        for raw in _SEED_EVENTS:
            session.add(
                CalendarEvent(
                    id=raw["id"],
                    title=raw["title"],
                    start_time=datetime.fromisoformat(raw["start_time"]),
                    end_time=datetime.fromisoformat(raw["end_time"]),
                )
            )
        logger.info("Seeded %d demo calendar events.", len(_SEED_EVENTS))
