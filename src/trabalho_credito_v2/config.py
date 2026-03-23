"""Constantes e configuracoes do projeto credit scoring."""

from pathlib import Path

import numpy as np
import pandas as pd


def _eom(yyyymm: str) -> pd.Timestamp:
    """Converte 'YYYY-MM' para Timestamp do ultimo dia do mes."""
    return pd.Timestamp(yyyymm) + pd.offsets.MonthEnd(0)


# -- Caminhos --
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DIR_OUTPUTS = PROJECT_ROOT / "data" / "outputs"
DIR_NOTEBOOKS = PROJECT_ROOT / "notebooks"

# -- Arquivos de dados --
PATH_DF_FINAL = DIR_OUTPUTS / "df_final.parquet"
PATH_DF_VAR = DIR_OUTPUTS / "df_var.parquet"
PATH_BIN = DIR_OUTPUTS / "bin.xlsx"
PATH_MISSING_SUB = DIR_OUTPUTS / "missing_sub_table.xlsx"

# -- Periodos de coleta --
DATE_START = "2014-01"
DATE_END = "2024-12"

# -- Limites de periodo --
DATA_MIN = _eom("2014-01")
DATA_MAX = _eom("2024-12")

# -- Particionamento de amostras --
TRAIN_END = _eom("2023-06")
OOT_END = _eom("2023-12")

# -- IFDATA: codigo de conta -> nome --
IFDATA_ACCOUNTS: dict[int, str] = {
    79647: "Tier_1",
    79648: "Tier_2",
    79649: "Capital",
    79650: "CRWA",
    79651: "MRWA",
    79656: "ORWA",
    79664: "BIS",
    79665: "RWA",
}

# -- BIS thresholds por periodo: (data_inicio, data_fim, threshold) --
# bis_flag = 1 quando BIS_linear < threshold
BIS_THRESHOLDS: list[tuple[pd.Timestamp | None, pd.Timestamp | None, float]] = [
    (None, _eom("2015-12"), 11.0),
    (_eom("2016-01"), _eom("2020-03"), 10.5),
    (_eom("2020-04"), _eom("2021-03"), 9.25),
    (_eom("2021-04"), _eom("2021-09"), 9.625),
    (_eom("2021-10"), _eom("2022-03"), 10.0),
    (_eom("2022-04"), None, 10.5),
]

# -- Definicao de default --
DEFAULT_CNPJ = "00253448"
DEFAULT_DATE = _eom("2018-04")

# -- Variaveis CAMELS --
# C01 usa BIS diretamente (nao BIS_linear)
# As demais usam contas COSIF como razoes
# Chaves sao str porque parquet serializa nomes de coluna como string
CAMELS_RATIOS: dict[str, dict] = {
    "A01": {
        "num": ["31500005", "31600008", "31700001", "31800004", "31900007"],
        "den": "31000000",
    },
    "A02": {"num": "CRWA_linear", "den": "31000000"},
    "M01": {"num": ["73000006", "83000003"], "den": ["10000007", "20000004"]},
    "E01": {"num": ["70000009", "80000006"], "den": "60000002"},
    "L01": {"num": "11000006", "den": "41000007"},
}

# -- Monotonic trends para OptimalBinning --
VAR_ASC = ["A01", "A02"]
VAR_DESC = ["C01", "M01", "E01", "L01"]
ALL_VARS = VAR_ASC + VAR_DESC

# -- Rating bins --
RATING_BINS = [-np.inf, 0.03, 0.53, 0.7, 0.99, np.inf]
RATING_LABELS = [5, 4, 3, 2, 1]

# -- PSI --
PSI_REFERENCE_DATE = _eom("2023-12")
PSI_DATES = [_eom("2023-12")] + [_eom(f"2024-{m:02d}") for m in range(1, 13)]

# -- Modelagem --
RANDOM_STATE = 42
TEST_SIZE = 0.30

# -- Colunas IFDATA para interpolacao --
INTERPOLATION_COLUMNS = ["Capital", "Tier_1", "Tier_2", "CRWA", "MRWA", "ORWA"]
