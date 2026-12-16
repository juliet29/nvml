from cyclopts import App

from nvml import dn
from nvml.constants import QOINames
from nvml.flearn.interfaces import KernelId
from nvml.rprep.fgraph.component_corr import assess_correlated_components
from p2.paths.active_paths import acp

rprep_app = App(
    name="rprep",
    help="Pre-analysis before running linear models. The integration of different sources (qois, explicit and graph features), testing correlations and other relationships",
)


@rprep_app.command()
def study_corr(
    true_run: bool = False,
    # save: bool = False,
    # njobs: int = 16,
):
    pca_path = acp.graph_feat.pca_h5
    qoi_path = acp.qois.dataset
    qoi: QOINames = dn.intake
    kernel_id = KernelId("wl", "int_ext")  # TODO: make acceptable with cyclopts

    output = assess_correlated_components(
        qoi, pca_path, qoi_path, kernel_id, test=not true_run
    )
