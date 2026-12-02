"""Create the MySQL database/tables and load the cleaned dataset and model metrics.

Run:  python -m database.initialize_db
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import DBAPIError

from database.connection import build_url, get_engine, get_session_factory
from database.crud import load_customers, replace_model_metrics
from src import config
from src.data_loader import load_clean

logger = logging.getLogger(__name__)
SCHEMA_PATH = Path(__file__).with_name("schema.sql")
SCHEMA_TABLES = ("customers", "predictions", "model_metrics")


class MissingTablespaceError(RuntimeError):
    """Raised when an existing InnoDB table has lost its tablespace file."""


def split_statements(sql: str) -> list[str]:
    """Split a SQL script on semicolons after stripping ``--`` comments."""
    sql = re.sub(r"--[^\n]*", "", sql)
    return [s.strip() for s in sql.split(";") if s.strip()]


def _mysql_error_number(exc: DBAPIError) -> int | None:
    original = exc.orig
    return getattr(original, "errno", None)


def _check_existing_tablespaces(engine: Engine) -> None:
    """Fail before CREATE TABLE IF NOT EXISTS masks a broken existing InnoDB table."""
    with engine.connect() as conn:
        database = conn.scalar(text("SELECT DATABASE()"))
        existing = set(conn.scalars(text(
            "SELECT TABLE_NAME FROM information_schema.TABLES "
            "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME IN "
            "('customers', 'predictions', 'model_metrics')"
        )))
        for table in SCHEMA_TABLES:
            if table not in existing:
                continue
            try:
                conn.execute(text(f"SELECT 1 FROM `{table}` LIMIT 1"))
            except DBAPIError as exc:
                if _mysql_error_number(exc) == 1812:
                    raise MissingTablespaceError(
                        f"MySQL reports a missing InnoDB tablespace for "
                        f"{database}.{table}. Initialization stopped without "
                        "dropping or changing any table. Back up the database, verify "
                        "the table is empty and check all foreign-key dependencies, "
                        "then repair only that table before rerunning initialization."
                    ) from exc
                raise


def create_schema() -> None:
    """Create the database (if needed) and tables using schema.sql (database name from DB_NAME)."""
    server_engine = create_engine(build_url(include_database=False), future=True)
    try:
        with server_engine.begin() as conn:
            conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{config.DB_NAME}` "
                              "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"))
    finally:
        server_engine.dispose()
    engine = get_engine()
    statements = [s for s in split_statements(SCHEMA_PATH.read_text())
                  if not s.upper().startswith(("CREATE DATABASE", "USE "))]
    _check_existing_tablespaces(engine)
    with engine.begin() as conn:
        for stmt in statements:
            conn.execute(text(stmt))
    logger.info("Schema created in database %s", config.DB_NAME)


def initialize(load_data: bool = True, load_metrics_file: bool = True) -> dict[str, int]:
    """Full initialisation. Returns counts of inserted rows."""
    create_schema()
    counts = {"customers": 0, "model_metrics": 0}
    with get_session_factory()() as session:
        if load_data:
            counts["customers"] = load_customers(session, load_clean())
        if load_metrics_file and config.METRICS_PATH.exists():
            from src.evaluate import load_metrics
            counts["model_metrics"] = replace_model_metrics(session, load_metrics())
    return counts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    print(initialize())
