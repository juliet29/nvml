from itertools import product
from pathlib import Path

import polars as pl
from loguru import logger
from sklearn.preprocessing import StandardScaler
from utils4plans.lists import chain_flatten

from nvml import dn
from nvml.constants import QOINames
from nvml.fexp.corr import find_uncorr_blocks
from nvml.flearn.interfaces import KernelId, PCAData
from nvml.rprep.pca_qoi_corr import CorrNames as cn
from nvml.rprep.reg_sources import QOIxFeatures, QOIxFgraph
from nvml.rrun.best_model import BestModel
from nvml.rrun.pca.find_best import score_and_sort
from nvml.rrun.run import run_one_or_more_reg
from nvml.rrun.utils import powerset

KIDs = [
    KernelId("sm", "normal_area_ratio"),
    KernelId("wl", "normal_area_ratio"),
    KernelId("wl", "int_ext"),
    KernelId("sm", "int_ext"),
]


def filter_pcs(path: Path):
    df = (
        (
            # remove components that are not significant -> CIs cross zero boundary
            pl.read_parquet(path)
            .with_columns(
                (pl.col(cn.low).sign() == pl.col(cn.high).sign()).alias(cn.sign)
            )
            .filter(pl.col(cn.sign))
        )
        .sort(by=pl.col(cn.pt_est).abs(), descending=True)
        ## get component as int -> TODO: re-run and fix this
        .with_columns(pl.col(dn.components).str.extract(r"(\d+)$").cast(pl.Int64))
    )
    return df


# TODO: can now combine these..
def make_groups_from_top_pcs(corr_path: Path, max_size: int = 8):  # todo: add to das
    pca_corr_df = filter_pcs(corr_path)
    indices = pca_corr_df.head(max_size).select(dn.components).to_series().to_list()
    items = [PCAData.cname(i) for i in indices]
    groups: list[tuple[str, ...]] = list(powerset(items))
    logger.info(f"Made {len(groups)} groups: {groups[0:3]}...{groups[-3:-1]}")
    return groups


# want to do all of these for all  four kernel, id combos -> add this later..
def pca_filtering_reg(
    sources: QOIxFgraph,
    qoi: QOINames,
    corr_path: Path,
    out_path: Path,
    test: bool = True,
):
    rdf = sources.reg_data()
    groups = make_groups_from_top_pcs(corr_path)
    run_one_or_more_reg(qoi, rdf, groups, out_path, test=test)


# Big and expensive! -> might consider adaptive sampling, but cheap enough to just brute force..
def pca_best_fexp_reg(
    source: QOIxFeatures,
    qoi: QOINames,
    filtering_reg_path: Path,
    best_model_path: Path,
    out_path: Path,
    tau: float,
    min_len: int,
    max_len: int,
    test: bool = True,
):
    reg_data = source.reg_data()
    bm = BestModel.load(best_model_path)
    top_pc_df = score_and_sort(filtering_reg_path)

    top_pcs = top_pc_df[dn.components].to_list()
    all_features = top_pcs + bm.features  # swap num rooms wih area?

    scaler = StandardScaler().set_output(transform="polars")
    sdf = scaler.fit_transform(reg_data.select(all_features))

    uncorr_blocks = find_uncorr_blocks(sdf, tau)
    groups = list(product(*uncorr_blocks.values()))
    ps_groups = chain_flatten([powerset(i, begin=min_len, end=max_len) for i in groups])
    ps_sets = list(set(ps_groups))
    logger.info(f"Made {len(ps_sets)} groups")

    # names from both, standardize => make it a fx in utils
    # breakpoint()
    run_one_or_more_reg(
        qoi, sdf.with_columns(reg_data[qoi]), ps_sets, out_path, test=test
    )

    # power set from both, 1 plot => best result at each k, for each kernelxschema pair
    # corss-calidation => of the best sets
