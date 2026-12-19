from typing import Callable, NamedTuple

from nvml.rrun.fexp.reg import (
    best_model_reg_with_coeffs,
    feature_filter_reg,
    top_parsimony_reg,
)


class Entry(NamedTuple):
    name: str
    fx: Callable  # [[str, ...]]


class PCA:
    pass
    # note: these are direction dependent!


class Fexp:
    # note: these are direction dependent!
    top_features = Entry("top_features", feature_filter_reg)
    parsimony = Entry("parsimony", top_parsimony_reg)
    best_model = Entry("best_model", best_model_reg_with_coeffs)


class RegressionRegisty:
    fexp: Fexp
    pass
