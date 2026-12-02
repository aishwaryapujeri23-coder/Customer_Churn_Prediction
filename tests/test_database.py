"""Database layer. CRUD logic runs on SQLite; MySQL integration tests run only if MySQL is reachable
(set DB_USER / DB_PASSWORD / DB_HOST in .env) and are SKIPPED otherwise."""

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import sessionmaker

from database import crud
from database.connection import DatabaseConfigError, build_url, check_connection
from database.initialize_db import (
    SCHEMA_PATH,
    MissingTablespaceError,
    _check_existing_tablespaces,
    split_statements,
)
from src import config
from src.evaluate import load_metrics


# ------------------------------------------------------------------ SQLite (logic)
def test_customers_load_is_idempotent_and_complete(sqlite_factory, clean_df):
    factory, _ = sqlite_factory
    with factory() as s:
        assert crud.load_customers(s, clean_df) == 7043
        assert crud.load_customers(s, clean_df) == 0
        assert crud.count_customers(s) == 7043
        c = crud.get_customer(s, clean_df.iloc[0]["customerID"])
        assert c.contract == clean_df.iloc[0]["Contract"] and c.churn in (True, False)


def test_customer_crud(sqlite_factory):
    factory, _ = sqlite_factory
    fields = dict(customer_id="T-1", gender="Male", senior_citizen=False, partner=True, dependents=False,
                  tenure=4, contract="One year", internet_service="DSL", monthly_charges=50.5, total_charges=202.0, churn=False)
    with factory() as s:
        crud.create_customer(s, **fields)
        assert crud.update_customer(s, "T-1", tenure=5).tenure == 5
        assert crud.update_customer(s, "missing", tenure=5) is None
        assert [c.customer_id for c in crud.list_customers(s, contract="One year")] == ["T-1"]
        assert crud.delete_customer(s, "T-1") and not crud.delete_customer(s, "T-1")


def test_prediction_storage_and_retrieval(sqlite_factory, clean_df):
    factory, _ = sqlite_factory
    known = clean_df.iloc[0]["customerID"]
    with factory() as s:
        crud.load_customers(s, clean_df.head(3))
        crud.save_prediction(s, {"customer_id": known, "churn_probability": 0.82, "predicted_churn": "Yes",
                                 "risk_category": "High", "model_name": "random_forest"})
        crud.save_prediction(s, {"customer_id": "UNKNOWN", "churn_probability": 0.1, "predicted_churn": "No",
                                 "risk_category": "Low", "model_name": "random_forest"})
        rows = crud.list_predictions(s)
        assert len(rows) == 2
        assert {r.customer_id for r in rows} == {known, None}
        top = crud.list_predictions(s, customer_id=known)[0]
        assert top.churn_probability == pytest.approx(0.82) and top.predicted_churn is True
        assert top.prediction_timestamp is not None
        assert crud.delete_prediction(s, top.prediction_id)


def test_model_metrics_replaced_from_real_report(sqlite_factory):
    factory, _ = sqlite_factory
    metrics = load_metrics()
    with factory() as s:
        crud.replace_model_metrics(s, metrics)
        crud.replace_model_metrics(s, metrics)           # replacing twice must not duplicate
        rows = crud.list_model_metrics(s)
    assert len(rows) == 4
    by = {r.model_name: r for r in rows}
    for name, m in metrics["models"].items():
        assert by[name].recall == pytest.approx(m["test"]["recall"])
        assert by[name].training_time == pytest.approx(m["training_time_seconds"])


def test_schema_sql_defines_required_tables():
    stmts = split_statements(SCHEMA_PATH.read_text())
    text_ = " ".join(stmts).lower()
    for table in ("customers", "predictions", "model_metrics"):
        assert f"create table if not exists {table}" in text_
    assert "foreign key" in text_ and "primary key" in text_ and "index" in text_


def test_missing_tablespace_fails_without_automatic_drop():
    class MySQLTablespaceError(Exception):
        errno = 1812

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def scalar(self, _statement):
            return "customer_churn_db"

        def scalars(self, _statement):
            return iter(["customers"])

        def execute(self, _statement):
            raise DBAPIError(None, None, MySQLTablespaceError())

    class Engine:
        def connect(self):
            return Connection()

    with pytest.raises(MissingTablespaceError, match="stopped without dropping"):
        _check_existing_tablespaces(Engine())


def test_build_url_requires_credentials(monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", "")
    monkeypatch.setattr(config, "DB_USER", "")
    with pytest.raises(DatabaseConfigError):
        build_url()


def test_check_connection_reports_failure_without_raising():
    ok, msg = check_connection(create_engine("sqlite:////nonexistent_dir/x.db"))
    assert ok is False and msg


# ------------------------------------------------------------------ MySQL (integration)
@pytest.fixture(scope="module")
def mysql_factory():
    if not config.DB_USER:
        pytest.skip("MySQL not configured (DB_USER not set) - see README, 'Database tests'")
    test_db = "customer_churn_test"
    server = URL.create(
        "mysql+mysqlconnector", config.DB_USER, config.DB_PASSWORD or None,
        config.DB_HOST, config.DB_PORT,
    )
    admin = create_engine(server)
    try:
        with admin.connect() as c:
            exists = c.execute(
                text("SELECT 1 FROM information_schema.SCHEMATA WHERE SCHEMA_NAME = :name"),
                {"name": test_db},
            ).scalar()
    except Exception as exc:  # noqa: BLE001 - distinguish an unavailable test server
        admin.dispose()
        pytest.skip(f"MySQL server not reachable: {type(exc).__name__}")
    admin.dispose()
    if not exists:
        pytest.skip(
            "MySQL integration tests require an administrator-precreated "
            "customer_churn_test database"
        )

    engine = create_engine(server.set(database=test_db))
    created_tables = []
    try:
        with engine.connect() as c:
            existing_tables = set(c.execute(
                text("SELECT TABLE_NAME FROM information_schema.TABLES "
                     "WHERE TABLE_SCHEMA = DATABASE()")
            ).scalars())
        if existing_tables:
            raise RuntimeError(
                "Refusing to run MySQL integration tests in a non-empty "
                f"{test_db} database: {sorted(existing_tables)}"
            )
        with engine.begin() as c:
            for stmt in split_statements(SCHEMA_PATH.read_text()):
                if not stmt.upper().startswith(("CREATE DATABASE", "USE ")):
                    c.execute(text(stmt))
                    table = next(
                        (name for name in ("customers", "predictions", "model_metrics")
                         if stmt.upper().startswith(f"CREATE TABLE IF NOT EXISTS {name.upper()}")),
                        None,
                    )
                    if table:
                        created_tables.append(table)
        yield sessionmaker(bind=engine, expire_on_commit=False), engine
    finally:
        if created_tables:
            with engine.begin() as c:
                c.exec_driver_sql("SET SESSION FOREIGN_KEY_CHECKS=0")
                try:
                    for table in reversed(created_tables):
                        c.exec_driver_sql(f"DROP TABLE `{table}`")
                finally:
                    c.exec_driver_sql("SET SESSION FOREIGN_KEY_CHECKS=1")
        if engine is not None:
            engine.dispose()


def test_mysql_connection_and_tables(mysql_factory):
    _, engine = mysql_factory
    assert check_connection(engine) == (True, "ok")
    assert {"customers", "predictions", "model_metrics"} <= set(inspect(engine).get_table_names())


def test_mysql_load_save_and_retrieve(mysql_factory, clean_df):
    factory, engine = mysql_factory
    with factory() as s:
        assert crud.load_customers(s, clean_df) == 7043
        cid = clean_df.iloc[1]["customerID"]
        p = crud.save_prediction(s, {"customer_id": cid, "churn_probability": 0.4321, "predicted_churn": "No",
                                     "risk_category": "Medium", "model_name": "xgboost"})
        got = crud.get_prediction(s, p.prediction_id)
        assert got.customer_id == cid and float(got.churn_probability) == pytest.approx(0.4321)
        assert int(s.execute(text("SELECT SUM(churn) FROM customers")).scalar()) == 1869
        crud.replace_model_metrics(s, load_metrics())
        assert len(crud.list_model_metrics(s)) == 4


def test_mysql_foreign_key_and_probability_check_enforced(mysql_factory):
    factory, _ = mysql_factory
    from sqlalchemy.exc import DatabaseError, IntegrityError
    with factory() as s:
        with pytest.raises((IntegrityError, DatabaseError)):
            s.execute(text("INSERT INTO predictions (customer_id, churn_probability, predicted_churn, risk_category, model_name) "
                           "VALUES ('NO-SUCH-ID', 0.5, 1, 'Medium', 'x')"))
            s.commit()
        s.rollback()
        with pytest.raises((IntegrityError, DatabaseError)):
            s.execute(text("INSERT INTO predictions (customer_id, churn_probability, predicted_churn, risk_category, model_name) "
                           "VALUES (NULL, 1.5, 1, 'High', 'x')"))
            s.commit()
        s.rollback()
