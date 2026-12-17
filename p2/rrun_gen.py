from cyclopts import App
from loguru import logger

from nvml import dn
from nvml.constants import QOINames
from nvml.fexp.data.interfaces import ExplicitFeatureDataPaths, FexpSource
from nvml.flearn.interfaces import KernelId
from nvml.rprep.col2 import FexpxFgraph, FgraphSource, QOIxFexp, QOIxFgraph
from nvml.rrun.fexp.reg import feature_filter_reg, top_features_reg
from nvml.rrun.pca.fexp_compare import compare_pcas_explicit_features
from nvml.rrun.pca.find_best import get_best_components
from nvml.rrun.pca.reg import pc_filter_reg
from nvml.rrun.pca.viz_sets import plot_best_sets
from nvml.xr_helpers import WindDirectionBinNames
from p2._utils import make_fexp_paths, make_summary_name
from p2.paths.active_paths import acp

rrun_app = App(
    name="rrun",
    help="Running regressions - creating summaries, coefficient data, and plots",
)


class RegTypes:
    pca_filter = "pca_filter"
    fexp_filter = "fexp_filter"
    fexp_top_powerset = "fexp_top_powerset"


best_kids = [
    KernelId("sm", "normal_area_ratio"),
    KernelId("wl", "normal_area_ratio"),
    KernelId("wl", "int_ext"),
    KernelId("sm", "int_ext"),
]


@rrun_app.command()
def trial_pca_reg(
    true_run: bool = True,
    qoi: QOINames = dn.intake,  # pyright: ignore[reportArgumentType]
    kid: KernelId = KernelId(kernel="sm", scheme="normal_area_ratio"),
    wind_dir: WindDirectionBinNames = "N",  # TODO: fix with das
):

    logger.info(f"Starting PCA regressions for {kid.get_name()}")
    sources = QOIxFgraph(
        FgraphSource(acp.graph_feat.pca_h5, acp.graph_feat.case_names, kid),
        acp.qois.dataset,
        wind_dir,
    )
    corr_path = acp.graph_feat.correlated_pcas(*kid.as_tuple, test=False)
    out_path = make_summary_name(qoi, RegTypes.pca_filter, acp, wind_dir, kid)

    pc_filter_reg(sources, qoi, corr_path, out_path, test=not true_run)


@rrun_app.command()
def trial_fexp_reg(
    true_run: bool = True,
    qoi: QOINames = dn.intake,  # pyright: ignore[reportArgumentType]
    wind_dir: WindDirectionBinNames = "N",  # TODO: fix with das
):

    sources = QOIxFexp(
        fexp=FexpSource(make_fexp_paths(acp), wind_dir), qoi_path=acp.qois.dataset
    )

    out_path = make_summary_name(qoi, RegTypes.fexp_filter, acp, wind_dir)
    feature_filter_reg(qoi, sources, out_path, test=not true_run)


@rrun_app.command()
def trial_top_features_reg(
    true_run: bool = True,
    qoi: QOINames = dn.intake,  # pyright: ignore[reportArgumentType]
    wind_dir: WindDirectionBinNames = "N",  # TODO: fix with das
):
    sources = QOIxFexp(
        fexp=FexpSource(make_fexp_paths(acp), wind_dir), qoi_path=acp.qois.dataset
    )
    summary_path = make_summary_name(qoi, RegTypes.fexp_filter, acp, wind_dir)
    out_path = make_summary_name(qoi, RegTypes.fexp_top_powerset, acp, wind_dir)
    top_features_reg(qoi, sources, summary_path, out_path, test=not true_run)


# -------------------------------------------------------
### --------------  EXPERIMENTAL  -----------------------
# -------------------------------------------------------


@rrun_app.command()
def prev_best_reg(
    wind_dir: WindDirectionBinNames = "N",  # TODO: fix with das
):
    paths = [
        make_summary_name(RegTypes.pca_filter, acp, ki, wind_dir) for ki in best_kids
    ]
    d = {k: v for k, v in zip(best_kids, paths)}
    plot_best_sets(d)  # pyright: ignore[reportArgumentType]


@rrun_app.command()
def prev_best_comp(
    kid: KernelId = KernelId(kernel="sm", scheme="normal_area_ratio"),
    wind_dir: WindDirectionBinNames = "N",  # TODO: fix with das
):
    path = make_summary_name(RegTypes.pca_filter, acp, kid, wind_dir)
    get_best_components(path)


@rrun_app.command()
def prev_fexp_compare(
    kid: KernelId = KernelId(kernel="sm", scheme="normal_area_ratio"),
    wind_dir: WindDirectionBinNames = "N",  # TODO: fix with das
):
    ep = acp.exp_feat
    sources = FexpxFgraph(
        FgraphSource(acp.graph_feat.pca_h5, acp.graph_feat.case_names, kid),
        ExplicitFeatureDataPaths(ep.const_features, ep.wdep_features),
        wind_dir,
    )
    summary_path = make_summary_name(RegTypes.pca_filter, acp, kid, wind_dir)
    comparison = compare_pcas_explicit_features(sources, summary_path)
