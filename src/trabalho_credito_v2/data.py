"""Carga de dados e particionamento de amostras."""

from pathlib import Path

import numpy as np
import pandas as pd

from trabalho_credito_v2.config import (
    DATA_MIN,
    OOT_END,
    PATH_DF_FINAL,
    PATH_DF_VAR,
    TRAIN_END,
)


def load_df_final(path: Path | str | None = None) -> pd.DataFrame:
    return pd.read_parquet(path or PATH_DF_FINAL)


def load_df_var(path: Path | str | None = None) -> pd.DataFrame:
    return pd.read_parquet(path or PATH_DF_VAR)


def add_date_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona DATA2 (str YYYY-MM), MES e ANO a partir de DATA (datetime64)."""
    df["DATA2"] = df["DATA"].dt.strftime("%Y-%m")
    df["MES"] = df["DATA"].dt.strftime("%m")
    df["ANO"] = df["DATA"].dt.strftime("%Y")
    return df


def assign_sample(df: pd.DataFrame) -> pd.DataFrame:
    """Atribui coluna 'sample' (train/oot/mr) baseado em DATA."""
    conditions = [
        (df["DATA"] >= DATA_MIN) & (df["DATA"] <= TRAIN_END),
        (df["DATA"] > TRAIN_END) & (df["DATA"] <= OOT_END),
    ]
    choices = ["train", "oot"]
    df["sample"] = np.select(conditions, choices, default="mr")
    return df


def split_samples(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Retorna (train, oot, mr) como copias independentes."""
    train = df.query('sample == "train"').copy()
    oot = df.query('sample == "oot"').copy()
    mr = df.query('sample == "mr"').copy()
    return train, oot, mr
