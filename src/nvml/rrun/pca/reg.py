from pathlib import Path

import polars as pl
from loguru import logger
from tqdm import tqdm
from utils4plans.io import make_dir
from utils4plans.lists import unnest

from nvml import das, dn
from nvml.constants import QOINames
from nvml.flearn.interfaces import KernelId, PCAData
from nvml.qoi.make_flow_data import QOIData
from nvml.rprep.col2 import RegData
from nvml.rprep.fgraph.filter_components import filter_pcs
from nvml.rrun.defn import add_lhs, combine_features, powerset
from nvml.rrun.interfaces import get_model_summary_data
from nvml.rrun.run import gamma_model
from nvml.xr_helpers import WindDirectionBinNames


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
    qoi: QOINames,
    pca_path: Path,
    qoi_path: Path,
    cases_path: Path,
    corr_path: Path,
    out_path: Path,
    kernel_id: KernelId,
    wind_drn: WindDirectionBinNames = das.wind_drn,
    test: bool = True,
):
    pass

    # TODO factor this out into an rprep util..
    pcad = PCAData.load(pca_path, kernel_id)
    qd = QOIData.load(qoi_path, wind_drn)
    rdf = RegData(
        qoi=qd.as_dataframe(), pcas=pcad.as_dataframe(cases_path)
    ).joined_on_case()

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
