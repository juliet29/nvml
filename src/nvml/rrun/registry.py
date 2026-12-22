from typing import Callable, Literal, NamedTuple

from nvml.rrun.best_model import save_best_model
from nvml.rrun.fexp.indoor_reg import indoor_reg_with_coeffs
from nvml.rrun.fexp.reg import (
    best_model_reg_with_coeffs,
    feature_filter_reg,
    top_parsimony_reg,
)
from nvml.rrun.pca.reg import pca_best_fexp_reg, pca_filtering_reg

PossibleFileTypes = Literal["parquet", "json"]


class Entry(NamedTuple):
    name: str
    fx: Callable  # [[str, ...]]
    stem: PossibleFileTypes

    @property
    def recipe(self):
        return self.name


class PCA:
    filtering = Entry("filtering", pca_filtering_reg, "parquet")
    fexp_pca = Entry("fxp_pca", pca_best_fexp_reg, "parquet")
    pass
    # note: these are direction dependent!


class Fexp:
    # note: these are direction dependent!
    top_features = Entry("top_features", feature_filter_reg, "parquet")
    parsimony = Entry("parsimony", top_parsimony_reg, "parquet")
    best_model_selection = Entry("best_model_selection", save_best_model, "json")
    best_model_coeffs = Entry(
        "best_model_coeffs", best_model_reg_with_coeffs, "parquet"
    )
    indoor_coeffs = Entry("indoor_coeffs", indoor_reg_with_coeffs, "parquet")


class RegressionRegisty:
    fexp = Fexp
    pca = PCA
    pass
