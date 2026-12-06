"""Engine, sessions and schema initialisation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event, inspect, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from pixeliq.core.errors import DatabaseUnavailableError
from pixeliq.db.models import SCHEMA_VERSION, Base, SchemaInfo

logger = logging.getLogger(__name__)


class DatabaseSchemaError(RuntimeError):
    """The database was written by a different schema version. The application refuses to start."""


class Database:
    def __init__(self, url: str) -> None:
        parsed = make_url(url)
        connect_args: dict[str, Any] = {}
        if parsed.get_backend_name() == "sqlite":
            database = parsed.database
            if database and database != ":memory:":
                Path(database).parent.mkdir(parents=True, exist_ok=True)
            # FastAPI runs sync routes in a thread pool; each session is used by one thread at a time.
            connect_args = {"check_same_thread": False, "timeout": 15}
        self.engine: Engine = create_engine(url, connect_args=connect_args)
        if parsed.get_backend_name() == "sqlite":
            event.listen(self.engine, "connect", _sqlite_pragmas)
        self.sessions = sessionmaker(self.engine, expire_on_commit=False)

    def initialise(self) -> None:
        """Verify an existing schema, then create missing tables and record the schema version.

        Every check runs before anything is written, so a database that is refused is left unchanged. Tables
        are created only in a database that has none of PIXELIQ's tables, or that already records this schema
        version. There are no migrations: a different version, PIXELIQ tables without a version, or a table
        whose columns differ from this version's raises DatabaseSchemaError.
        """
        existing = set(inspect(self.engine).get_table_names())
        ours = {table.name: table for table in Base.metadata.sorted_tables}
        if SchemaInfo.__tablename__ in existing:
            try:
                with self.sessions() as session:
                    stored = sorted(row.version for row in session.scalars(select(SchemaInfo)))
            except SQLAlchemyError as exc:
                raise DatabaseSchemaError("the database's schema version table is unreadable; use a new "
                                          "database file") from exc
            if stored not in ([], [SCHEMA_VERSION]):
                raise DatabaseSchemaError(f"database schema version {stored} differs from {SCHEMA_VERSION}; "
                                          "use a new database file or migrate it explicitly")
            if not stored and existing & (set(ours) - {SchemaInfo.__tablename__}):
                raise DatabaseSchemaError("database has PIXELIQ tables but no schema version; use a new database "
                                          "file or migrate it explicitly")
        elif existing & set(ours):
            found = ", ".join(sorted(existing & set(ours)))
            raise DatabaseSchemaError(f"database already has tables named {found} without a PIXELIQ schema "
                                      "version; use a new database file")
        inspector = inspect(self.engine)
        for name in sorted(existing & set(ours)):
            columns = {column["name"] for column in inspector.get_columns(name)}
            if columns != set(ours[name].columns.keys()):
                raise DatabaseSchemaError(f"table {name} does not match schema version {SCHEMA_VERSION}; use a new "
                                          "database file or migrate it explicitly")
        Base.metadata.create_all(self.engine)
        with self.sessions.begin() as session:
            if session.scalars(select(SchemaInfo)).first() is None:
                session.add(SchemaInfo(id=1, version=SCHEMA_VERSION))
        logger.info("database ready (schema version %d)", SCHEMA_VERSION)

    def ping(self) -> bool:
        try:
            with self.engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            return True
        except SQLAlchemyError:
            logger.warning("database ping failed", exc_info=True)
            return False

    def session(self) -> Session:
        return self.sessions()

    def dispose(self) -> None:
        self.engine.dispose()


def _sqlite_pragmas(connection: Any, _record: Any) -> None:
    cursor = connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.close()


def unavailable(exc: SQLAlchemyError) -> DatabaseUnavailableError:
    logger.error("database error: %s", type(exc).__name__, exc_info=exc)
    return DatabaseUnavailableError("The analysis history database is unavailable.")
