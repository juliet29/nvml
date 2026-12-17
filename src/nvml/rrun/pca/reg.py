from pathlib import Path

from loguru import logger

from nvml import dn
from nvml.constants import QOINames
from nvml.flearn.interfaces import PCAData
from nvml.rprep.col2 import QOIxFgraph
from nvml.rprep.fgraph.filter_components import filter_pcs
from nvml.rrun.defn import powerset
from nvml.rrun.run import run_and_summarize_many_reg


# TODO: can now combine these..
def make_groups_from_top_pcs(corr_path: Path, max_size: int = 8):  # todo: add to das
    pca_corr_df = filter_pcs(corr_path)
    indices = pca_corr_df.head(max_size).select(dn.components).to_series().to_list()
    items = [PCAData.cname(i) for i in indices]
    groups: list[tuple[str, ...]] = list(powerset(items))
    logger.info(f"Made {len(groups)} groups: {groups[0:3]}...{groups[-3:-1]}")
    return groups


def pc_filter_reg(
    sources: QOIxFgraph,
    qoi: QOINames,
    corr_path: Path,
    out_path: Path,
    test: bool = True,
):
    rdf = sources.reg_data()
    groups = make_groups_from_top_pcs(corr_path)
    run_and_summarize_many_reg(qoi, rdf, groups, out_path, test)
