"""I/O centralizado com criacao automatica de diretorios."""

from pathlib import Path

import pandas as pd


def _ensure_dir(path: str | Path) -> Path:
    """Garante que o diretorio pai existe."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_parquet(df: pd.DataFrame, path: str | Path) -> None:
    """Salva DataFrame como parquet, criando diretorios se necessario."""
    _ensure_dir(path)
    df.to_parquet(path)


def save_excel(
    df: pd.DataFrame,
    path: str | Path,
    **kwargs: object,
) -> None:
    """Salva DataFrame como Excel, criando diretorios se necessario."""
    _ensure_dir(path)
    df.to_excel(path, **kwargs)


def save_excel_sheets(
    sheets: dict[str, pd.DataFrame],
    path: str | Path,
    engine: str = "xlsxwriter",
) -> None:
    """Salva multiplos DataFrames como sheets de um Excel."""
    p = _ensure_dir(path)
    with pd.ExcelWriter(p, engine=engine) as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name)
