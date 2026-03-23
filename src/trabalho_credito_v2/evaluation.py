"""Avaliacao de modelos: ROC/AUC, rating, KS, PSI."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)

from trabalho_credito_v2.config import (
    PSI_DATES,
    PSI_REFERENCE_DATE,
    RATING_BINS,
    RATING_LABELS,
)


def compute_roc_auc(
    y_true: pd.Series,
    y_pred: pd.Series,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Calcula ROC curve e AUC."""
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    roc_auc = auc(fpr, tpr)
    return fpr, tpr, roc_auc


def assign_rating(predicted_good: pd.Series) -> pd.Series:
    """Atribui rating 1-5 baseado em predicted_good usando pd.cut."""
    return pd.cut(
        predicted_good,
        bins=RATING_BINS,
        labels=RATING_LABELS,
        right=True,
    ).astype(int)


def build_rating_pivot(
    df: pd.DataFrame,
    dates: list[pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Constroi pivot de contagem de bancos por rating para cada data."""
    if dates is None:
        dates = PSI_DATES

    banks = df["INSTITUICAO"].unique()
    banco_rate = pd.DataFrame(banks, columns=["INSTITUICAO"])

    for date in dates:
        label = date.strftime("%Y%m")
        month_data = df[df["DATA"] == date][["rating", "INSTITUICAO"]].rename(
            columns={"rating": f"rating_{label}"}
        )
        banco_rate = banco_rate.merge(month_data, on="INSTITUICAO", how="left")

    return banco_rate


def compute_psi(
    banco_rate: pd.DataFrame,
    reference_date: pd.Timestamp | None = None,
    dates: list[pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Calcula Population Stability Index a partir do rating pivot."""
    if reference_date is None:
        reference_date = PSI_REFERENCE_DATE
    if dates is None:
        dates = PSI_DATES

    ratings = sorted(RATING_LABELS)
    rating_df = pd.DataFrame(ratings, columns=["Rating"])

    # Contagem por rating para cada data
    psi_data = rating_df.copy()
    for date in dates:
        label = date.strftime("%Y%m")
        col = f"rating_{label}"
        if col in banco_rate.columns:
            counts = (
                banco_rate.groupby(col)["INSTITUICAO"]
                .count()
                .reset_index()
                .rename(columns={col: "Rating", "INSTITUICAO": f"#IF_{label}"})
            )
            counts["Rating"] = counts["Rating"].astype(int)
            psi_data = psi_data.merge(counts, on="Rating", how="left")

    # Referencia
    ref_label = reference_date.strftime("%Y%m")
    ref_col = f"#IF_{ref_label}"
    ref_total = psi_data[ref_col].sum()

    # Calcular PSI para cada data
    psi_results = []
    for date in dates:
        label = date.strftime("%Y%m")
        count_col = f"#IF_{label}"
        if count_col not in psi_data.columns:
            continue
        p_ref = psi_data[ref_col] / ref_total
        p_curr = psi_data[count_col] / ref_total
        # Evitar log(0) e divisao por 0
        p_ref_safe = p_ref.replace(0, 1e-10)
        p_curr_safe = p_curr.replace(0, 1e-10)
        psi_val = ((p_ref_safe - p_curr_safe) * np.log(p_ref_safe / p_curr_safe)).sum()
        psi_results.append({"DATA": date, "psi": psi_val})

    return pd.DataFrame(psi_results)


def compute_ks_table(
    df: pd.DataFrame,
    target_col: str,
    prob_col: str,
    bins: list[float],
) -> pd.DataFrame:
    """Calcula tabela KS (Kolmogorov-Smirnov)."""
    data = df[[target_col, prob_col]].copy()
    data["target0"] = 1 - data[target_col]
    data["bucket"] = pd.cut(data[prob_col], bins)

    grouped = data.groupby("bucket", observed=False)
    kstable = grouped[prob_col].min().round(2).rename("min_score").reset_index()
    kstable["max_score"] = grouped[prob_col].max().round(2).values
    kstable["events"] = grouped[target_col].sum().values
    kstable["nonevents"] = grouped["target0"].sum().values

    kstable = kstable.sort_values("min_score", ascending=False).reset_index(drop=True)

    total_events = data[target_col].sum()
    total_nonevents = data["target0"].sum()

    kstable["event_rate"] = (kstable["events"] / total_events).map("{:.2%}".format)
    kstable["nonevent_rate"] = (kstable["nonevents"] / total_nonevents).map(
        "{:.2%}".format
    )
    kstable["cum_eventrate"] = (kstable["events"] / total_events).cumsum()
    kstable["cum_noneventrate"] = (kstable["nonevents"] / total_nonevents).cumsum()
    kstable["KS"] = (
        np.round(kstable["cum_eventrate"] - kstable["cum_noneventrate"], 3) * 100
    )
    kstable["bad_rate"] = (
        1 - kstable["events"] / (kstable["events"] + kstable["nonevents"])
    ).map("{:.2%}".format)
    kstable["total_rate"] = (
        (kstable["events"] + kstable["nonevents"]) / (total_events + total_nonevents)
    ).map("{:.2%}".format)

    kstable.index = range(1, len(bins))
    kstable.index.name = "Decile"

    return kstable[
        [
            "min_score",
            "max_score",
            "events",
            "nonevents",
            "bad_rate",
            "total_rate",
            "KS",
        ]
    ]


def eval_model_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    y_prob: pd.Series | None = None,
) -> dict:
    """Calcula metricas de avaliacao unificadas."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_prob is not None:
        fpr, tpr, roc_auc = compute_roc_auc(y_true, y_prob)
        metrics["auc"] = roc_auc
        metrics["fpr"] = fpr
        metrics["tpr"] = tpr
    return metrics
