import numpy as np
import polars as pl
import statsmodels.api as sm
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from nvml.rrun.model_types import ModelNames, models
from nvml.rrun.results import ModelFitData as mfd
from nvml.rrun.utils import make_defn

PC_TOKEN = "components_"
FAMILY = "family"
BEST_OVERALL = "best_overall"
EXPLICIT_ONLY = "explicit_only"
EXPLAINED_DEVIANCE_CV = "explained_deviance_cv"
N_PCS = "n_pcs"


def best_model_per_n(summary: pl.DataFrame, pcs_allowed: bool) -> pl.DataFrame:
    converged = summary.filter(pl.col(mfd.converged))
    candidates = (
        converged
        if pcs_allowed
        else converged.filter(~pl.col(mfd.defn).str.contains(PC_TOKEN))
    )
    return (
        candidates.sort(mfd.explained_deviance, descending=True)
        .group_by(mfd.n_features)
        .first()
        .sort(mfd.n_features)
    )


def cross_validated_dev_explained(
    reg_data: pl.DataFrame,
    response: str,
    features: tuple[str, ...],
    model_name: ModelNames,
    n_splits: int,
    random_state: int,
) -> float:
    defn = make_defn(response, features)
    build_model = models[model_name]
    model_template = build_model(defn, reg_data)
    assert isinstance(model_template, sm.GLM)
    family = model_template.family
    actual = reg_data[response].to_numpy()
    oof_predicted = np.empty(reg_data.height)
    oof_null = np.empty(reg_data.height)

    def score_fold(train_idx: np.ndarray, test_idx: np.ndarray):
        train, test = reg_data[train_idx], reg_data[test_idx]
        scaler = StandardScaler().set_output(transform="polars")
        train_scaled = train.with_columns(scaler.fit_transform(train.select(features)))
        test_scaled = test.with_columns(scaler.transform(test.select(features)))
        fitted = build_model(defn, train_scaled).fit()
        oof_predicted[test_idx] = np.asarray(fitted.predict(test_scaled))
        oof_null[test_idx] = train[response].to_numpy().mean()

    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for train_idx, test_idx in splitter.split(np.arange(reg_data.height)):
        score_fold(train_idx, test_idx)

    model_deviance = family.deviance(actual, oof_predicted)
    null_deviance = family.deviance(actual, oof_null)
    return 1.0 - model_deviance / null_deviance


def evaluate_pca_fexp(
    summary: pl.DataFrame,
    reg_data: pl.DataFrame,
    model_name: ModelNames = "gamma",
    n_splits: int = 10,
    random_state: int = 0,
) -> pl.DataFrame:
    selections = {
        BEST_OVERALL: best_model_per_n(summary, pcs_allowed=True),
        EXPLICIT_ONLY: best_model_per_n(summary, pcs_allowed=False),
    }

    def row_for(family: str, record: dict) -> dict:
        features = tuple(record[mfd.features])
        return {
            FAMILY: family,
            mfd.n_features: record[mfd.n_features],
            N_PCS: sum(feature.startswith(PC_TOKEN) for feature in features),
            mfd.features: list(features),
            mfd.defn: record[mfd.defn],
            mfd.explained_deviance: record[mfd.explained_deviance],
            EXPLAINED_DEVIANCE_CV: cross_validated_dev_explained(
                reg_data, record[mfd.qoi], features, model_name, n_splits, random_state
            ),
            mfd.aic: record[mfd.aic],
            mfd.bic: record[mfd.bic],
        }

    rows = []
    for family, selected in selections.items():
        for record in selected.iter_rows(named=True):
            rows.append(row_for(family, record))

    return pl.DataFrame(rows).sort([FAMILY, mfd.n_features])
