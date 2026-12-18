from pathlib import Path
from typing import Callable, Literal

import numpy as np  # noqa: F401
import polars as pl
import statsmodels.api as sm
import statsmodels.formula.api as smf
from loguru import logger
from tqdm import tqdm
from utils4plans.io import make_dir
from utils4plans.lists import unnest

from nvml.constants import QOINames
from nvml.rrun.defn import add_lhs, combine_features
from nvml.rrun.results import get_model_summary_data


def gamma_model(model_def: str, df: pl.DataFrame):
    gamma_family = sm.families.Gamma(link=sm.families.links.Log())
    model = smf.glm(formula=model_def, data=df, family=gamma_family)
    return model


def gaussian_model(model_def: str, df: pl.DataFrame):
    model = smf.glm(formula=model_def, data=df, family=sm.families.Gaussian())
    return model


def beta_model(model_def: str, df: pl.DataFrame):
    gamma_family = sm.families.Beta(link=sm.families.links.Log())
    model = smf.glm(formula=model_def, data=df, family=gamma_family)
    return model


def binomial_model(model_def: str, df: pl.DataFrame):
    model = smf.glm(formula=model_def, data=df, family=sm.families.Binomial())
    return model


def multinomial_model(model_def: str, df: pl.DataFrame):
    return smf.mnlogit(model_def, data=df)


ModelNames = Literal["gamma", "gaussian", "binomial", "multinomial"]

models: dict[ModelNames, Callable[[str, pl.DataFrame], sm.GLM]] = {
    "gamma": gamma_model,
    "gaussian": gaussian_model,
}


def run_one_reg(
    qoi: QOINames,
    model_name: ModelNames,
    group: tuple[str, ...],
    df: pl.DataFrame,
    get_coeff: bool = False,
):
    features = list(group)
    defn = add_lhs(qoi, combine_features(features))
    mfx = models[model_name]
    model = mfx(defn, df).fit()
    summary = get_model_summary_data(defn, model)
    if get_coeff:
        coeffs = get_model_summary_data(defn, model)
        return summary, coeffs
    return summary, None


def run_and_summarize_many_reg(
    qoi: QOINames,
    df: pl.DataFrame,
    _groups: list[tuple[int, ...]],
    out_path: Path,
    test: bool = True,
    model_name: ModelNames = "gamma",  # TODO: fix for intake / ui
):
    groups = _groups[1:5] if test else _groups

    res = [run_one_reg(qoi, model_name, i, df) for i in tqdm(groups)]
    summaries, _ = unnest(res)

    result_df = pl.from_dicts(summaries)
    make_dir(out_path)
    result_df.write_parquet(out_path)

    logger.success(f"Saved to {out_path}")


# def multi_model_save_joblib(
#     batch_name: str, defs: list[str], models: list[sm.GLM], path: Path
# ):
#     d = {d: m for d, m in zip(defs, models)}
#     p = path / f"{batch_name}.joblib"
#     make_dir(p)
#     joblib.dump(d, p)
#     logger.info(f"Saved to {p}")
