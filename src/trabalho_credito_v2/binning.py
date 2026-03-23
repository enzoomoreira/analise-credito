"""OptimalBinning, WoE transformation e missing value substitution."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from optbinning import OptimalBinning


@dataclass
class BinningResult:
    """Resultado do fit_binning_woe."""

    bin_tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    iv_values: dict[str, float] = field(default_factory=dict)
    missing_sub: dict[str, float] = field(default_factory=dict)
    split_final: dict[str, list[float]] = field(default_factory=dict)


def _find_missing_substitution(
    ob: OptimalBinning,
    splits: list[float],
    median_val: float,
) -> float:
    """Encontra valor de substituicao para missing baseado no event rate mais proximo."""
    bt = ob.binning_table.build().reset_index()
    bins_er = bt.query(
        'Bin != "Special" and Bin != "" and Bin != "Missing" and Bin != "Totals"'
    )["Event rate"].tolist()
    miss_er = bt.query('Bin == "Missing"')["Event rate"].tolist()

    missing_distance = np.abs(np.subtract(bins_er, miss_er).tolist()).tolist()
    missing_idx = missing_distance.index(min(missing_distance))

    if len(splits) == 0:
        return median_val
    elif missing_idx == 0:
        return splits[0] - 0.001
    else:
        return splits[min(missing_idx - 1, len(splits) - 1)]


def fit_binning_woe(
    df: pd.DataFrame,
    y: pd.Series,
    var_asc: list[str],
    var_desc: list[str],
    mr_df: pd.DataFrame | None = None,
    max_n_bins: int = 6,
) -> BinningResult:
    """Executa OptimalBinning + WoE para todas as variaveis.

    Adiciona colunas {var}_woe ao df (e mr_df se fornecido) in-place.
    """
    result = BinningResult()

    all_vars = [(v, "ascending") for v in var_asc] + [
        (v, "descending") for v in var_desc
    ]

    for var_name, trend in all_vars:
        x = df[var_name].values

        # Fit inicial para obter splits e missing_sub
        ob = OptimalBinning(
            name=var_name,
            dtype="numerical",
            solver="cp",
            prebinning_method="quantile",
            divergence="iv",
            monotonic_trend=trend,
            max_n_bins=max_n_bins,
        )
        ob.fit(x, y)
        splits = ob.splits.tolist()

        # Substituicao de missing
        missing_sub_val = _find_missing_substitution(
            ob, splits, float(df[var_name].median())
        )
        result.missing_sub[var_name] = missing_sub_val

        # Criar versao sem null (snull)
        x_snull = np.where(np.isnan(x), missing_sub_val, x)

        # Re-fit com dados sem null
        var_snull = f"{var_name}_snull"
        ob_snull = OptimalBinning(
            name=var_snull,
            dtype="numerical",
            solver="cp",
            prebinning_method="quantile",
            divergence="iv",
            monotonic_trend=trend,
            max_n_bins=max_n_bins,
        )
        ob_snull.fit(x_snull, y)

        # Guardar resultados
        result.bin_tables[var_name] = pd.DataFrame(ob_snull.binning_table.build())
        result.split_final[var_name] = ob_snull.splits.tolist()

        # IV
        iv_val = result.bin_tables[var_name]["IV"].iloc[-1]
        result.iv_values[var_name] = iv_val

        # WoE transform no df principal
        df[f"{var_name}_woe"] = ob_snull.transform(x_snull, metric="woe")

        # WoE transform no mr
        if mr_df is not None:
            x_mr = mr_df[var_name].values
            x_mr_snull = np.where(np.isnan(x_mr), missing_sub_val, x_mr)
            mr_df[f"{var_name}_woe"] = ob_snull.transform(x_mr_snull, metric="woe")

    return result


def export_binning_results(
    result: BinningResult,
    dir_outputs: str,
) -> None:
    """Exporta bin tables e missing_sub_table para Excel."""
    from trabalho_credito_v2.io import save_excel, save_excel_sheets

    save_excel_sheets(result.bin_tables, f"{dir_outputs}/bin.xlsx")

    missing_df = pd.DataFrame([result.missing_sub])
    save_excel(missing_df, f"{dir_outputs}/missing_sub_table.xlsx")
