"""Construcao de variaveis: default, BIS flag, interpolacao, CAMELS."""

import numpy as np
import pandas as pd

from trabalho_credito_v2.config import (
    BIS_THRESHOLDS,
    CAMELS_RATIOS,
    DEFAULT_CNPJ,
    DEFAULT_DATE,
    INTERPOLATION_COLUMNS,
)


def create_default_indicator(df: pd.DataFrame) -> pd.DataFrame:
    """Cria coluna ind_default: 1 para (CNPJ, DATA) de default conhecido."""
    df["ind_default"] = np.where(
        (df["CNPJ_8"] == DEFAULT_CNPJ) & (df["DATA"] == DEFAULT_DATE), 1, 0
    )
    return df


def create_rolling_forward_12m(
    df: pd.DataFrame,
    flag_col: str,
    prefix: str,
    include_current: bool = True,
) -> pd.Series:
    """Cria indicador 12 meses forward-looking a partir de flag_col.

    Reproduz exatamente o comportamento original:
    - sort_values(['CNPJ_8','DATA']) para cada shift, mas resultado
      fica alinhado com o indice original do df.
    """
    sorted_idx = df.sort_values(["CNPJ_8", "DATA"]).index
    grouped = df.loc[sorted_idx].groupby("CNPJ_8")[flag_col]

    if include_current:
        # tp1 = current value, tp2..tp12 = shift(-1) .. shift(-11)
        shifts = [df[flag_col]]
        for i in range(1, 12):
            shifts.append(grouped.shift(-i).reindex(df.index))
    else:
        # b1..b12 = shift(-1) .. shift(-12)
        shifts = []
        for i in range(1, 13):
            shifts.append(grouped.shift(-i).reindex(df.index))

    flag_sum = pd.concat(shifts, axis=1).sum(axis=1)
    return (flag_sum >= 1).astype(int)


def interpolate_ifdata(df: pd.DataFrame) -> pd.DataFrame:
    """Interpolacao linear trimestral->mensal das colunas IFDATA por CNPJ.

    Reproduz exatamente:
    ```
    Capital_linear = df.sort_values(['CNPJ_8','DATA']).groupby('CNPJ_8')['Capital']
        .apply(lambda g: g.interpolate(method='linear'))
    df['Capital_linear'] = Capital_linear.reset_index(level=0, drop=True)
    ```
    """
    col_map = {
        "Capital": "Capital_linear",
        "Tier_1": "Tier1_linear",
        "Tier_2": "Tier2_linear",
        "CRWA": "CRWA_linear",
        "MRWA": "MRWA_linear",
        "ORWA": "ORWA_linear",
    }

    for col in INTERPOLATION_COLUMNS:
        col_linear = col_map[col]
        interpolated = (
            df.sort_values(["CNPJ_8", "DATA"])
            .groupby("CNPJ_8")[col]
            .apply(lambda g: g.interpolate(method="linear"))
        )
        df[col_linear] = interpolated.reset_index(level=0, drop=True)

    # RWA_linear = CRWA_linear + MRWA_linear + ORWA_linear (NaN tratado como 0)
    df["RWA_linear"] = (
        df["CRWA_linear"].fillna(0)
        + df["MRWA_linear"].fillna(0)
        + df["ORWA_linear"].fillna(0)
    )

    # BIS_linear = (Capital_linear / RWA_linear) * 100
    df["BIS_linear"] = np.where(
        df["Capital_linear"].isna(),
        np.nan,
        np.where(
            df["Capital_linear"] == 0,
            0.0,
            df["Capital_linear"] / df["RWA_linear"] * 100,
        ),
    )

    return df


def create_bis_flag(
    df: pd.DataFrame,
    bis_col: str = "BIS_linear",
    null_is_flag: bool = True,
) -> pd.Series:
    """Cria bis_flag usando thresholds por periodo.

    null_is_flag=True: NaN BIS -> flag=1 (bis_flag, penaliza falta de dados)
    null_is_flag=False: NaN BIS -> flag=0 (bis_flag2, nao penaliza)
    """
    conditions = []
    for start, end, threshold in BIS_THRESHOLDS:
        cond = (df[bis_col] < threshold) & df[bis_col].notna()
        if start is not None:
            cond &= df["DATA"] >= start
        if end is not None:
            cond &= df["DATA"] <= end
        conditions.append(cond)

    any_breach = np.zeros(len(df), dtype=bool)
    for cond in conditions:
        any_breach |= cond.values

    if null_is_flag:
        result = np.where(any_breach | df[bis_col].isna(), 1, 0)
    else:
        result = np.where(any_breach, 1, 0)

    return pd.Series(result, index=df.index)


def apply_last_date_adjustment(
    df: pd.DataFrame,
    bis_12m_col: str,
    bis_flag_col: str,
) -> pd.DataFrame:
    """Ajusta ind_default_12m_bis: para datas >= ultima data do bis_flag,
    usa o valor do bis_flag da ultima data."""
    last_flag = (
        df.sort_values("DATA")
        .groupby("CNPJ_8", as_index=False)
        .agg(bis_flag_last_date=("DATA", "last"), bis_flag_adj=(bis_flag_col, "last"))
    )
    df = df.merge(last_flag, on="CNPJ_8", how="left")
    df[bis_12m_col] = np.where(
        df["DATA"] >= df["bis_flag_last_date"],
        df["bis_flag_adj"],
        df[bis_12m_col],
    )
    df = df.drop(columns=["bis_flag_last_date", "bis_flag_adj"])
    return df


def compute_target(
    ind_default_12m: pd.Series,
    ind_default_12m_bis: pd.Series,
) -> pd.Series:
    """target = 1 se default OU BIS distress nos proximos 12 meses."""
    return ((ind_default_12m == 1) | (ind_default_12m_bis == 1)).astype(int)


def _safe_ratio(
    numerator: pd.Series,
    denominator: pd.Series,
) -> pd.Series:
    """Divisao segura: retorna NaN quando denominador eh 0 ou NaN."""
    return np.where(
        (denominator == 0) | denominator.isna(),
        np.nan,
        numerator / denominator,
    )


def compute_camels_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Constroi todas as variaveis CAMELS a partir de config."""
    # C01 = BIS (direto, nao eh razao)
    df["C01"] = df["BIS"]

    for name, spec in CAMELS_RATIOS.items():
        num_cols = spec["num"]
        den_cols = spec["den"]

        if isinstance(num_cols, list):
            numerator = df[num_cols].sum(axis=1, skipna=True, min_count=1)
        else:
            numerator = df[num_cols]

        if isinstance(den_cols, list):
            denominator = df[den_cols].sum(axis=1, skipna=True, min_count=1)
        else:
            denominator = df[den_cols]

        df[name] = _safe_ratio(numerator, denominator)

    return df
