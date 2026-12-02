"""Dataset loading and train/test splitting."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

logger = logging.getLogger(__name__)


def load_raw(path: Path | str = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Load the untouched raw CSV (everything read as-is, no coercion)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Place the IBM Telco CSV there "
            "(see README, 'Place the dataset')."
        )
    return pd.read_csv(path)


def load_clean(path: Path | str = config.CLEAN_DATA_PATH) -> pd.DataFrame:
    """Load the cleaned dataset; build it from the raw file if it does not exist yet."""
    from src.preprocessing import clean_data, save_clean  # local import avoids a cycle

    path = Path(path)
    if path.exists():
        return pd.read_csv(path)
    logger.info("Cleaned dataset missing at %s - creating it from the raw file", path)
    df = clean_data(load_raw())
    save_clean(df, path)
    return df


def make_split(df: pd.DataFrame, save: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split (shared by all four models). Optionally persisted."""
    train, test = train_test_split(
        df, test_size=config.TEST_SIZE, stratify=df[config.TARGET],
        random_state=config.RANDOM_STATE,
    )
    train, test = train.sort_index(), test.sort_index()
    if save:
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        train.to_csv(config.TRAIN_DATA_PATH, index=False)
        test.to_csv(config.TEST_DATA_PATH, index=False)
        logger.info("Saved split: train=%d test=%d", len(train), len(test))
    return train, test


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the persisted split; create it if absent."""
    if config.TRAIN_DATA_PATH.exists() and config.TEST_DATA_PATH.exists():
        return pd.read_csv(config.TRAIN_DATA_PATH), pd.read_csv(config.TEST_DATA_PATH)
    return make_split(load_clean())
