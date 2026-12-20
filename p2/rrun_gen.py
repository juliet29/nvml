import polars as pl
from cyclopts import App
from loguru import logger

from nvml import dn
from nvml.constants import QOINames
from nvml.fexp.interfaces import FexpSource
from nvml.flearn.interfaces import KernelId
from nvml.rprep.col2 import FgraphSource, QOIxFexp, QOIxFgraph
from nvml.rrun.best_model import select_best_model
from nvml.rrun.fexp.reg import (
    best_model_reg_with_coeffs,
    feature_filter_reg,
    top_parsimony_reg,
)
from nvml.rrun.registry import Entry
from nvml.rrun.registry import RegressionRegisty as rr
from nvml.rrun.viz.all_figs import RrunArtifacts, RrunArtifactSet
from nvml.rrun.viz.viz_fexp_parsimony import plot_top_parsimony
from nvml.xr_helpers import WindDirectionBinNames
from p2._settings import settings
from p2._utils import (
    make_best_model_coeffs_name,
    make_best_model_name,
    make_fexp_paths,
    make_summary_name,
)
from p2.paths.active_paths import ActivePaths, acp
from p2.paths.out_paths import FigurePaths

rrun_app = App(
    name="rrun",
    help="Running regressions - creating summaries, coefficient data, and plots",
)


# TODO: feels like something that belongs in src / config, not here
best_kids = [
    KernelId("sm", "normal_area_ratio"),
    KernelId("wl", "normal_area_ratio"),
    KernelId("wl", "int_ext"),
    KernelId("sm", "int_ext"),
]


def get_fexp_details(
    acp: ActivePaths, qoi: QOINames, wind_drn: WindDirectionBinNames, entry: Entry
):
    sources = QOIxFexp(
        fexp=FexpSource(make_fexp_paths(acp), wind_drn), qoi_path=acp.qoi_paths.dataset
    )
    reg_spec = acp.reg_spec(entry, qoi, wind_drn)
    return sources, reg_spec


@rrun_app.command()
def trial_pca_reg(
    true_run: bool = True,
    qoi: QOINames = dn.intake,
    kid: KernelId = KernelId(kernel="sm", scheme="normal_area_ratio"),
    wind_drn: WindDirectionBinNames = acp.provenance.wind_drn,
):

    logger.info(f"Starting PCA regressions for {kid.get_name()}")
    sources = QOIxFgraph(
        FgraphSource(acp.graph_feat_paths.pca_h5, acp.graph_feat_paths.case_names, kid),
        acp.qoi_paths.dataset,
        wind_drn,
    )
    corr_path = acp.graph_feat_paths.correlated_pcas(*kid.as_tuple, test=False)
    # TODO: fix  how out_path is made
    # out_path = make_summary_name(qoi, RegTypes.pca_filter, acp, wind_drn, kid)

    # pc_filter_reg(sources, qoi, corr_path, out_path, test=not true_run)


@rrun_app.command()
def trial_fexp_reg(
    true_run: bool = True,
    qoi: QOINames = dn.intake,
    wind_drn: WindDirectionBinNames = acp.provenance.wind_drn,
):
    src, spec = get_fexp_details(acp, qoi, wind_drn, rr.fexp.top_features)

    out_path = acp.regression_paths.reg_result(*spec.file_name_components)
    feature_filter_reg(
        qoi,
        src,
        out_path,
        tau=acp.provenance.explicit_feature_max_corr,
        test=not true_run,
    )


@rrun_app.command()
def trial_fexp_parsimony_reg(
    true_run: bool = True,
    qoi: QOINames = dn.intake,
    wind_drn: WindDirectionBinNames = acp.provenance.wind_drn,
):
    rps = acp.regression_paths.reg_result

    dep_spec = acp.reg_spec(rr.fexp.top_features, qoi, wind_drn)
    dep_path = rps(*dep_spec.file_name_components)

    src, spec = get_fexp_details(acp, qoi, wind_drn, rr.fexp.parsimony)
    out_path = rps(*spec.file_name_components)

    top_parsimony_reg(qoi, src, dep_path, out_path, test=not true_run)


@rrun_app.command()
def make_best_model(
    true_run: bool = True,
    qoi: QOINames = dn.intake,
    wind_drn: WindDirectionBinNames = "N",
):
    # TODO: this is getting redundant.. only realated to rreg, should think of better approach..

    rps = acp.regression_paths.reg_result
    dep_spec = acp.reg_spec(rr.fexp.parsimony, qoi, wind_drn)
    dep_path = rps(*dep_spec.file_name_components)

    best = select_best_model(dep_path, acp.provenance.parsimony_criterion)
    best.save(make_best_model_name(qoi, acp, wind_drn))
    logger.success(f"Best model ({acp.provenance.parsimony_criterion}): {best.defn}")


@rrun_app.command()
def make_best_model_coeffs(
    qoi: QOINames = dn.intake,
    wind_drn: WindDirectionBinNames = "N",
):
    source = QOIxFexp(
        fexp=FexpSource(make_fexp_paths(acp), wind_drn), qoi_path=acp.qoi_paths.dataset
    )
    best_model_path = make_best_model_name(qoi, acp, wind_drn)
    out_path = make_best_model_coeffs_name(qoi, acp, wind_drn)
    best_model_reg_with_coeffs(qoi, source, best_model_path, out_path)


@rrun_app.command()
def make_figs(
    wind_drn: WindDirectionBinNames = "N",
    only: frozenset[RrunArtifacts] = frozenset(),
):
    output_path = settings.path_to_figures / FigurePaths.rrun
    parsimony_path = make_summary_name(
        dn.intake, RegTypes.fexp_top_powerset, acp, wind_drn
    )
    coeff_path = make_best_model_coeffs_name(dn.intake, acp, wind_drn)
    best_model_path = make_best_model_name(dn.intake, acp, wind_drn)
    RrunArtifactSet(output_path, parsimony_path, coeff_path, best_model_path).generate(
        only
    )


# -------------------------------------------------------
### --------------  EPHERMERAL  -----------------------
# -------------------------------------------------------


@rrun_app.command()
def prev_figs(
    wind_drn: WindDirectionBinNames = "N",
):
    output_path = settings.path_to_temp / "rrun"
    lacp = acp._replace(regression_selection="v1", qois_selection="v1")
    parsimony_path = make_summary_name(
        dn.intake, RegTypes.fexp_top_powerset, lacp, wind_drn
    )
    coeff_path = make_best_model_coeffs_name(dn.intake, lacp, wind_drn)
    best_model_path = make_best_model_name(dn.intake, lacp, wind_drn)
    fs = RrunArtifactSet(output_path, parsimony_path, coeff_path, best_model_path)
    figs = {RrunArtifacts.fexp_coeffs}
    fs.generate(only=frozenset(figs))


### --- explicit features tests -------


@rrun_app.command()
def study_filter_reg():

    wind_drn = "N"
    qoi = dn.intake
    # lacp = acp._replace(regression_selection="v1", qois_selection="v1")

    # out_path = make_summary_name(qoi, RegTypes.fexp_top_powerset, acp, wind_drn)
    out_path = settings.path_to_temp / "regs" / "fexp_filter.parquet"

    df = pl.read_parquet(out_path)
    plot_top_parsimony(df)
    pass


@rrun_app.command()
def prev_powerset_fexp():

    wind_drn = "N"
    qoi = dn.intake
    lacp = acp._replace(regression_selection="v1", qois_selection="v1")

    out_path = make_summary_name(qoi, RegTypes.fexp_top_powerset, lacp, wind_drn)
    df = pl.read_parquet(out_path)
    plot_top_parsimony(df)
    pass


### --- PCA tests -------


# @rrun_app.command()
# def prev_best_reg(
#     wind_drn: WindDirectionBinNames = acp.provenance.wind_drn,
# ):
#     paths = [
#         make_summary_name(RegTypes.pca_filter, acp, ki, wind_drn) for ki in best_kids
#     ]
#     d = {k: v for k, v in zip(best_kids, paths)}
#     plot_best_sets(d)  # pyright: ignore[reportArgumentType]
#
#
# @rrun_app.command()
# def prev_best_comp(
#     kid: KernelId = KernelId(kernel="sm", scheme="normal_area_ratio"),
#     wind_drn: WindDirectionBinNames = acp.provenance.wind_drn,
# ):
#     path = make_summary_name(RegTypes.pca_filter, acp, kid, wind_drn)
#     get_best_components(path)
#
#
# @rrun_app.command()
# def prev_fexp_compare(
#     kid: KernelId = KernelId(kernel="sm", scheme="normal_area_ratio"),
#     wind_drn: WindDirectionBinNames = acp.provenance.wind_drn,
# ):
#     ep = acp.exp_feat
#     sources = FexpxFgraph(
#         FgraphSource(acp.graph_feat.pca_h5, acp.graph_feat.case_names, kid),
#         ExplicitFeatureDataPaths(ep.const_features, ep.wdep_features),
#         wind_drn,
#     )
#     summary_path = make_summary_name(RegTypes.pca_filter, acp, kid, wind_drn)
#     comparison = compare_pcas_explicit_features(sources, summary_path)
