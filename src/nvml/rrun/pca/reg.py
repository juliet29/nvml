from pathlib import Path

from loguru import logger
from ptpython.repl import embed

from nvml import dn
from nvml.constants import QOINames
from nvml.flearn.interfaces import KernelId, PCAData
from nvml.rprep.pca_qoi_corr import filter_pcs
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
    run_one_or_more_reg(qoi, rdf, groups, out_path, test)


def pca_best_fexp_reg(
    source: QOIxFeatures,
    qoi: QOINames,
    filtering_reg_path: Path,
    best_model_path: Path,
    out_path: Path,
):
    reg_data = source.reg_data()
    bm = BestModel.load(best_model_path)
    top_pcs = score_and_sort(filtering_reg_path)
    all_features = []  # names from both, standardize => make it a fx in utils
    embed(globals(), locals(), vi_mode=True)

    # power set from both, 1 plot => best result at each k, for each kernelxschema pair
