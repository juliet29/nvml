from cyclopts import App

from nvml import dn
from nvml.constants import QOINames
from nvml.flearn.interfaces import KernelId
from nvml.rprep.fgraph.component_corr import assess_and_save_correlated_components
from nvml.rprep.fgraph.filter_components import filter_pcs
from p2._active_study import active_study

rprep_app = App(
    name="rprep",
    help="Pre-analysis before running linear models. The integration of different sources (qois, explicit and graph features), testing correlations and other relationships",
)


@rprep_app.command()
def make_corr(
    true_run: bool = False,
    kid: KernelId = KernelId(kernel="wl", scheme="int_ext"),
):
    pca_path = active_study.graph_feat_paths.pca_h5
    qoi_path = active_study.qoi_paths.dataset
    case_path = active_study.graph_feat_paths.case_names

    out_path = active_study.graph_feat_paths.correlated_pcas(
        *kid.as_tuple, test=not true_run
    )  # TODO: give its own directory for rprep
    qoi: QOINames = dn.intake

    pr = active_study.provenance

    assess_and_save_correlated_components(
        qoi,
        pca_path,
        qoi_path,
        case_path,
        out_path,
        kid,
        wind_drn=pr.wind_drn,
        var_exp_perc=pr.percentage_of_variance_explained,
        random_state=pr.random_state,
        test=not true_run,
    )


@rprep_app.command()
def get_corr(kid: KernelId = KernelId(kernel="wl", scheme="int_ext")):
    from ptpython.repl import embed  # noqa

    path = active_study.graph_feat_paths.correlated_pcas(*kid.as_tuple, test=False)
    df = filter_pcs(path)
    embed(globals(), locals(), vi_mode=True)
