from itertools import product
from pathlib import Path

import polars as pl
from loguru import logger

from nvml.constants import QOINames
from nvml.fexp.corr import find_uncorr_blocks
from nvml.rprep.col2 import QOIxFexp
from nvml.rrun.best_model import BestModel
from nvml.rrun.results import ModelFitData
from nvml.rrun.run import run_one_or_more_reg
from nvml.rrun.utils import powerset


def feature_filter_reg(
    qoi: QOINames,
    source: QOIxFexp,
    out_path: Path,
    tau: float,
    test: bool = True,
):
    blocks_dict = find_uncorr_blocks(source.fexp.frame(), tau)
    groups = list(product(*blocks_dict.values()))

    logger.info(f"Made {len(groups)} groups: {groups[0:3]}...{groups[-3:-1]}")
    run_one_or_more_reg(qoi, source.reg_data(), groups, out_path, test=test)


def top_parsimony_reg(
    qoi: QOINames,
    source: QOIxFexp,
    summary_path: Path,
    out_path: Path,
    test: bool = True,
):
    summary = pl.read_parquet(summary_path)
    top_features = summary.sort(ModelFitData.explained_deviance, descending=True)[
        ModelFitData.features
    ][0]
    groups = list(powerset(top_features))

    logger.info(f"Made {len(groups)} groups from top model: {top_features}")
    run_one_or_more_reg(qoi, source.reg_data(), groups, out_path, test=test)


def best_model_reg_with_coeffs(
    qoi: QOINames, source: QOIxFexp, best_model_path: Path, out_path: Path
):
    logger.debug(best_model_path)
    # NOTE: using categorical features for final regressions
    bm = BestModel.load(best_model_path)
    groups = [tuple(bm.features_with_max_degree_capped)]
    logger.debug(groups)
    run_one_or_more_reg(
        qoi,
        source.reg_data(with_categorical=True),
        groups,
        out_path,
        with_coeffs=True,
        test=False,
    )
