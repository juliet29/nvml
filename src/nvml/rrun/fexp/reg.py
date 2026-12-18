from itertools import product
from pathlib import Path

import polars as pl
from loguru import logger

from nvml import das
from nvml.constants import QOINames
from nvml.fexp.corr import find_uncorr_blocks
from nvml.rprep.col2 import QOIxFexp
from nvml.rrun.defn import powerset
from nvml.rrun.results import ModelFitData
from nvml.rrun.run import run_and_summarize_many_reg


def feature_filter_reg(
    qoi: QOINames,
    source: QOIxFexp,
    out_path: Path,
    tau: float = das.explicit_feature_max_corr,
    test: bool = True,
):
    blocks_dict = find_uncorr_blocks(source.fexp.frame(), tau)
    groups = list(product(*blocks_dict.values()))
    # pprint(groups)
    # strs = [combine_features(i) for i in groups]
    # pprint(strs)
    # breakpoint()

    logger.info(f"Made {len(groups)} groups: {groups[0:3]}...{groups[-3:-1]}")
    run_and_summarize_many_reg(qoi, source.reg_data(), groups, out_path, test)


def top_features_reg(
    qoi: QOINames,
    source: QOIxFexp,
    summary_path: Path,
    out_path: Path,
    test: bool = True,
):
    summary = pl.read_parquet(summary_path)
    top_defn = summary.sort(ModelFitData.explained_deviance, descending=True)[
        ModelFitData.defn
    ][0]
    rhs = top_defn.split("~", 1)[1]
    top_features = [term.strip() for term in rhs.split("+")]
    groups = list(powerset(top_features))

    logger.info(f"Made {len(groups)} groups from top model: {top_features}")
    run_and_summarize_many_reg(qoi, source.reg_data(), groups, out_path, test)
