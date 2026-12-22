from itertools import product
from pathlib import Path
from typing import get_args

import polars as pl
from loguru import logger
from ptpython.repl import embed  # noqa
from tqdm import tqdm
from utils4plans.io import make_dir

from nvml import dn
from nvml.constants import QOINames
from nvml.fexp.corr import find_uncorr_blocks
from nvml.fexp.interfaces import ExplicitFeatureDataPaths, FexpSource
from nvml.rprep.reg_sources import QOIxFexp
from nvml.rrun.best_model import BestModel
from nvml.rrun.results import ModelFitData
from nvml.rrun.run import run_one_or_more_reg
from nvml.rrun.utils import powerset
from nvml.xr_helpers import CardinalWindDirectionBinNames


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


def best_model_reg_with_coeffs_all_drns(
    qoi: QOINames,
    fexp_paths: ExplicitFeatureDataPaths,
    qoi_path: Path,
    best_model_path: Path,
    out_path: Path,
):

    logger.debug(best_model_path)
    # NOTE: using categorical features for final regressions
    bm = BestModel.load(best_model_path)
    groups = [tuple(bm.features_with_max_degree_capped)]
    logger.debug(groups)

    def run_per_drn(d: CardinalWindDirectionBinNames):
        source = QOIxFexp(FexpSource(fexp_paths, d), qoi_path)

        res_df = run_one_or_more_reg(
            qoi,
            source.reg_data(with_categorical=True),
            groups,
            out_path,
            with_coeffs=True,
            test=False,
            save=False,
        )
        assert res_df is not None
        return res_df.with_columns(pl.lit(d).alias(dn.wind_sector))

    dfs = [
        run_per_drn(d)
        for d in tqdm(
            get_args(CardinalWindDirectionBinNames),
            desc="collecting coeffs for different wrind drns",
        )
    ]
    # embed(globals(), locals(), vi_mode=True)

    make_dir(out_path)
    pl.concat(dfs).write_parquet(out_path)
    logger.success(f"Saved all wind drn coeffs to {out_path}")
