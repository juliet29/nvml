from pathlib import Path

import polars as pl
from loguru import logger
from tqdm import tqdm
from utils4plans.io import make_dir
from utils4plans.lists import unnest

from nvml import dn
from nvml.constants import QOINames
from nvml.flearn.interfaces import PCAData
from nvml.rprep.col2 import QOIxFgraph
from nvml.rprep.fgraph.filter_components import filter_pcs
from nvml.rrun.defn import add_lhs, combine_features, powerset
from nvml.rrun.results import get_model_summary_data
from nvml.rrun.run import gamma_model


def make_groups(pca_corr_df: pl.DataFrame, max_size: int = 8):
    items = pca_corr_df.head(max_size).select(dn.components).to_series().to_list()
    groups: list[tuple[int, ...]] = list(powerset(items))
    logger.info(f"Made {len(groups)} groups: {groups[0:3]}...{groups[-3:-1]}")
    return groups


def run_one_reg(
    qoi: QOINames, group: tuple[int, ...], df: pl.DataFrame, get_coeff: bool = False
):
    features = [PCAData.cname(i) for i in group]
    defn = add_lhs(qoi, combine_features(features))
    model = gamma_model(defn, df).fit()
    summary = get_model_summary_data(defn, model)
    if get_coeff:
        coeffs = get_model_summary_data(defn, model)
        return summary, coeffs
    return summary, None


def run_many_reg(
    sources: QOIxFgraph,
    qoi: QOINames,
    corr_path: Path,
    out_path: Path,
    test: bool = True,
):
    rdf = sources.reg_data()

    pca_corr_df = filter_pcs(corr_path)

    _groups = make_groups(pca_corr_df)
    groups = _groups[1:5] if test else _groups

    res = [run_one_reg(qoi, i, rdf) for i in tqdm(groups)]
    summaries, _ = unnest(res)

    result_df = pl.from_dicts(summaries)
    make_dir(out_path)
    result_df.write_parquet(out_path)

    logger.success(f"Saved to {out_path}")


# another fx to get coeff data..
# then two kinds of plots..
