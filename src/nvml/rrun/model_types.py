from typing import Callable, Literal

import numpy as np  # noqa: F401
import polars as pl
import statsmodels.api as sm
import statsmodels.formula.api as smf


def gamma_model(model_def: str, df: pl.DataFrame):
    gamma_family = sm.families.Gamma(link=sm.families.links.Log())
    model = smf.glm(formula=model_def, data=df, family=gamma_family)
    return model


def gaussian_model(model_def: str, df: pl.DataFrame):
    model = smf.glm(formula=model_def, data=df, family=sm.families.Gaussian())
    return model


# def beta_model(model_def: str, df: pl.DataFrame):
#     gamma_family = sm.families.Beta(link=sm.families.links.Log())
#     model = smf.glm(formula=model_def, data=df, family=gamma_family)
#     return model
#


def binomial_model(model_def: str, df: pl.DataFrame):
    model = smf.glm(formula=model_def, data=df, family=sm.families.Binomial())
    return model


def multinomial_model(model_def: str, df: pl.DataFrame):
    return smf.mnlogit(model_def, data=df)


ModelNames = Literal["gamma", "gaussian", "binomial", "multinomial"]

models: dict[ModelNames, Callable[[str, pl.DataFrame], sm.GLM | sm.MNLogit]] = {
    "gamma": gamma_model,
    "gaussian": gaussian_model,
    "binomial": binomial_model,
    "multinomial": multinomial_model,
}  # TODO: the callers determine the types..
