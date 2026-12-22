from pathlib import Path

import polars as pl
from loguru import logger
from ptpython.repl import embed  # noqa
from tqdm import tqdm
from utils4plans.io import make_dir

from nvml.constants import QOINames
from nvml.rrun.model_types import ModelNames, models
from nvml.rrun.results import get_coeff_data, get_model_summary_data
from nvml.rrun.utils import make_defn


def run_one_reg(
    qoi: QOINames,
    model_name: ModelNames,
    group: tuple[str, ...],
    df: pl.DataFrame,
):

    defn = make_defn(qoi, group)
    # embed(globals(), locals(), vi_mode=True)

    mfx = models[model_name]
    model = mfx(defn, df).fit()
    return model, defn


def run_reg_get_summary(
    qoi: QOINames,
    model_name: ModelNames,
    group: tuple[str, ...],
    df: pl.DataFrame,
):
    model, defn = run_one_reg(qoi, model_name, group, df)
    return get_model_summary_data(qoi, group, defn, model)


def run_reg_get_coeffs(
    qoi: QOINames,
    model_name: ModelNames,
    group: tuple[str, ...],
    df: pl.DataFrame,
):
    model, defn = run_one_reg(qoi, model_name, group, df)
    return get_coeff_data(qoi, group, defn, model)


def run_one_or_more_reg(
    qoi: QOINames,  # TODO: instead => checl that the qoi is in the df
    df: pl.DataFrame,
    _groups: list[tuple[str, ...]],
    out_path: Path,
    with_coeffs: bool = False,
    test: bool = True,
    save: bool = True,
    model_name: ModelNames = "gamma",  # TODO: fix for intake / ui
):
    groups = _groups[1:5] if test else _groups

    if with_coeffs:
        dfs = [run_reg_get_coeffs(qoi, model_name, i, df) for i in tqdm(groups)]
        result_df = pl.concat(dfs)
    else:
        summaries = [run_reg_get_summary(qoi, model_name, i, df) for i in tqdm(groups)]
        result_df = pl.from_dicts(summaries)

    if save:
        make_dir(out_path)
        result_df.write_parquet(out_path)
        logger.success(f"Saved to {out_path}")
        return
    else:
        return result_df
