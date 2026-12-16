from cyclopts import App

from nvml import dn
from nvml.constants import QOINames
from nvml.flearn.interfaces import KernelId
from nvml.rprep.fgraph.component_corr import assess_and_save_correlated_components
from p2.paths.active_paths import acp

rprep_app = App(
    name="rprep",
    help="Pre-analysis before running linear models. The integration of different sources (qois, explicit and graph features), testing correlations and other relationships",
)


@rprep_app.command()
def study_corr(
    true_run: bool = False,
    kid: KernelId = KernelId(kernel="wl", scheme="int_ext"),
    # save: bool = False,
    # njobs: int = 16,
):
    pca_path = acp.graph_feat.pca_h5
    qoi_path = acp.qois.dataset
    case_path = acp.graph_feat.case_names

    out_path = acp.graph_feat.correlated_pcas(*kid.as_tuple, test=not true_run)
    qoi: QOINames = dn.intake

    assess_and_save_correlated_components(
        qoi, pca_path, qoi_path, case_path, out_path, kid, test=not true_run
    )
