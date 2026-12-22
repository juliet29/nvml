import polars as pl

from nvml.flearn.interfaces import KernelId
from nvml.rrun.model_types import ModelNames
from nvml.rrun.pca.eval_reg import (
    BEST_OVERALL,
    EXPLAINED_DEVIANCE_CV,
    EXPLICIT_ONLY,
    FAMILY,
    N_PCS,
    evaluate_pca_fexp,
)
from nvml.rrun.results import ModelFitData as mfd

FEATURE_SET = "feature_set"
GAIN_OVER_EXPLICIT = "gain_over_explicit"
EXPLICIT = "explicit"


def tabulate_pca_eval(
    cells: list[tuple[KernelId, pl.DataFrame, pl.DataFrame]],
    random_state: int,
    n_splits: int = 10,
    model_name: ModelNames = "gamma",
    max_n: int = 8,
) -> pl.DataFrame:
    def peak(results: pl.DataFrame, family: str) -> dict:
        capped = results.filter(
            (pl.col(FAMILY) == family) & (pl.col(mfd.n_features) <= max_n)
        )
        return capped.sort(EXPLAINED_DEVIANCE_CV, descending=True).head(1).to_dicts()[0]

    evaluated = [
        (kid, evaluate_pca_fexp(summary, reg_data, model_name, n_splits, random_state))
        for kid, summary, reg_data in cells
    ]
    explicit_peak = peak(evaluated[0][1], EXPLICIT_ONLY)
    explicit_cv = explicit_peak[EXPLAINED_DEVIANCE_CV]

    def summary_row(feature_set: str, row: dict) -> dict:
        return {
            FEATURE_SET: feature_set,
            mfd.n_features: row[mfd.n_features],
            N_PCS: row[N_PCS],
            EXPLAINED_DEVIANCE_CV: row[EXPLAINED_DEVIANCE_CV],
            GAIN_OVER_EXPLICIT: row[EXPLAINED_DEVIANCE_CV] - explicit_cv,
        }

    rows = [summary_row(EXPLICIT, explicit_peak)]
    for kid, results in evaluated:
        rows.append(summary_row(f"{kid.kernel} / {kid.scheme}", peak(results, BEST_OVERALL)))
    return pl.DataFrame(rows)
