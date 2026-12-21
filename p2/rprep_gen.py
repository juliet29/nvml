from cyclopts import App

from nvml import dn
from nvml.constants import QOINames
from nvml.flearn.interfaces import KernelId
from nvml.rprep.fgraph.component_corr import assess_and_save_correlated_components
from nvml.rprep.fgraph.filter_components import filter_pcs
from p2._active_study import active_study as acy

rprep_app = App(
    name="rprep",
    help="Pre-analysis before running linear models. The integration of different sources (qois, explicit and graph features), testing correlations and other relationships",
)


@rprep_app.command()
def make_corr(
    test: bool = True,
    kid: KernelId = KernelId(kernel="wl", scheme="int_ext"),
):
    pca_path = acy.graph_feat_paths.pca_h5
    qoi_path = acy.qoi_paths.dataset
    case_path = acy.graph_feat_paths.case_names

    out_path = acy.graph_feat_paths.correlated_pcas(
        *kid.as_tuple, test=test
    )  # TODO: give its own directory for rprep
    qoi: QOINames = dn.intake

    pr = acy.provenance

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
        test=test,
    )
    if not test:
        acy.graph_feat_spec(kid).write_spec(out_path)


@rprep_app.command()
def get_corr(kid: KernelId = KernelId(kernel="wl", scheme="int_ext")):
    from ptpython.repl import embed  # noqa

    path = acy.graph_feat_paths.correlated_pcas(*kid.as_tuple, test=False)
    df = filter_pcs(path)
    embed(globals(), locals(), vi_mode=True)
