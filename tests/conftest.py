"""Shared fixtures."""
from __future__ import annotations

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from database.models import Base
from src import config
from src.data_loader import load_clean, load_raw, load_split
from src.preprocessing import clean_data, prepare_xy


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    return load_raw()


@pytest.fixture(scope="session")
def clean_df(raw_df) -> pd.DataFrame:
    return clean_data(raw_df)


@pytest.fixture(scope="session")
def split():
    return load_split()


@pytest.fixture(scope="session")
def test_xy(split):
    return prepare_xy(split[1])


@pytest.fixture(scope="session")
def sample_customer(split) -> dict:
    return split[1].iloc[0].drop(config.TARGET).to_dict()


@pytest.fixture(scope="session")
def predictor():
    from src.predict import ChurnPredictor
    return ChurnPredictor()


@pytest.fixture()
def sqlite_factory():
    """In-memory SQLite session factory (logic tests; MySQL-specific tests are separate)."""
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    yield sessionmaker(bind=engine, expire_on_commit=False), engine
    engine.dispose()
