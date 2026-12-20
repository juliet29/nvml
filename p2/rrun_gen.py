import polars as pl
from cyclopts import App
from loguru import logger

from nvml import dn
from nvml.constants import QOINames
from nvml.fexp.interfaces import FexpSource
from nvml.flearn.interfaces import KernelId
from nvml.rprep.col2 import FgraphSource, QOIxFexp, QOIxFgraph
from nvml.rrun.best_model import save_best_model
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
from p2._active_study import ActiveStudy, active_study
from p2._settings import settings
from p2._utils import (
    make_summary_name,
)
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


def make_in_out_paths(ast: ActiveStudy, in_: Entry, out: Entry, qoi, wind_drn):
    def m(e: Entry):
        rps = ast.regression_paths.reg_result
        s = ast.reg_spec(e, qoi, wind_drn)
        return rps(*s.file_name_components)

    return m(in_), m(out)


def make_src(
    active_study: ActiveStudy,
    wind_drn: WindDirectionBinNames,
):

    return QOIxFexp(
        fexp=FexpSource(active_study.utils.make_fexp_paths(), wind_drn),
        qoi_path=active_study.qoi_paths.dataset,
    )


def make_fig_paths(active_study: ActiveStudy, wind_drn):
    rps = active_study.regression_paths.reg_result
    eh = rr.fexp
    regs = [eh.parsimony, eh.best_model_coeffs, eh.best_model_selection]
    qoi = dn.intake
    paths = [
        rps(*active_study.reg_spec(s, qoi, wind_drn).file_name_components) for s in regs
    ]
    return paths
    pass


@rrun_app.command()
def trial_pca_reg(
    true_run: bool = True,
    qoi: QOINames = dn.intake,
    kid: KernelId = KernelId(kernel="sm", scheme="normal_area_ratio"),
    wind_drn: WindDirectionBinNames = active_study.provenance.wind_drn,
):

    logger.info(f"Starting PCA regressions for {kid.get_name()}")
    sources = QOIxFgraph(
        FgraphSource(
            active_study.graph_feat_paths.pca_h5,
            active_study.graph_feat_paths.case_names,
            kid,
        ),
        active_study.qoi_paths.dataset,
        wind_drn,
    )
    corr_path = active_study.graph_feat_paths.correlated_pcas(*kid.as_tuple, test=False)
    # TODO: fix  how out_path is made
    # out_path = make_summary_name(qoi, RegTypes.pca_filter, active_study, wind_drn, kid)

    # pc_filter_reg(sources, qoi, corr_path, out_path, test=not true_run)


@rrun_app.command()
def trial_fexp_reg(
    true_run: bool = True,
    qoi: QOINames = dn.intake,
    wind_drn: WindDirectionBinNames = active_study.provenance.wind_drn,
):

    src = make_src(active_study, wind_drn)
    spec = active_study.reg_spec(rr.fexp.top_features, qoi, wind_drn)
    out_path = active_study.regression_paths.reg_result(*spec.file_name_components)

    feature_filter_reg(
        qoi,
        src,
        out_path,
        tau=active_study.provenance.explicit_feature_max_corr,
        test=not true_run,
    )


@rrun_app.command()
def trial_fexp_parsimony_reg(
    true_run: bool = True,
    qoi: QOINames = dn.intake,
    wind_drn: WindDirectionBinNames = active_study.provenance.wind_drn,
):

    dep_path, out_path = make_in_out_paths(
        active_study,
        rr.fexp.top_features,
        rr.fexp.parsimony,
        qoi,
        wind_drn,
    )
    src = make_src(active_study, wind_drn)

    top_parsimony_reg(qoi, src, dep_path, out_path, test=not true_run)


@rrun_app.command()
def make_best_model(
    qoi: QOINames = dn.intake,
    wind_drn: WindDirectionBinNames = "N",
):

    dep_path, out_path = make_in_out_paths(
        active_study, rr.fexp.parsimony, rr.fexp.best_model_selection, qoi, wind_drn
    )
    save_best_model(dep_path, out_path, active_study.provenance.parsimony_criterion)


@rrun_app.command()
def make_best_model_coeffs(
    qoi: QOINames = dn.intake,
    wind_drn: WindDirectionBinNames = "N",
):

    dep_path, out_path = make_in_out_paths(
        active_study,
        rr.fexp.best_model_selection,
        rr.fexp.best_model_coeffs,
        qoi,
        wind_drn,
    )
    src = make_src(active_study, wind_drn)
    best_model_reg_with_coeffs(qoi, src, dep_path, out_path)


@rrun_app.command()
def make_figs(
    wind_drn: WindDirectionBinNames = "N",
    only: frozenset[RrunArtifacts] = frozenset(),
):

    output_path = settings.path_to_figures / FigurePaths.rrun
    paths = make_fig_paths(active_study, wind_drn)

    RrunArtifactSet(output_path, *paths, profile=settings.figure_profile).generate(only)


# -------------------------------------------------------
### --------------  EPHERMERAL  -----------------------
# -------------------------------------------------------


@rrun_app.command()
def prev_figs(
    wind_drn: WindDirectionBinNames = "N",
):
    output_path = settings.path_to_temp / "rrun"
    lacp = active_study._replace(regression_selection="v1", qois_selection="v1")

    paths = make_fig_paths(lacp, wind_drn)
    fs = RrunArtifactSet(output_path, *paths, profile=settings.figure_profile)
    figs = {RrunArtifacts.fexp_coeffs}
    fs.generate(only=frozenset(figs))


### --- explicit features tests -------


@rrun_app.command()
def study_filter_reg():

    wind_drn = "N"
    qoi = dn.intake
    # lacp = active_study._replace(regression_selection="v1", qois_selection="v1")

    # out_path = make_summary_name(qoi, RegTypes.fexp_top_powerset, active_study, wind_drn)
    out_path = settings.path_to_temp / "regs" / "fexp_filter.parquet"

    df = pl.read_parquet(out_path)
    plot_top_parsimony(df)
    pass


@rrun_app.command()
def prev_powerset_fexp():

    wind_drn = "N"
    qoi = dn.intake
    lacp = active_study._replace(regression_selection="v1", qois_selection="v1")

    out_path = make_summary_name(qoi, RegTypes.fexp_top_powerset, lacp, wind_drn)
    df = pl.read_parquet(out_path)
    plot_top_parsimony(df)
    pass


### --- PCA tests -------


# @rrun_app.command()
# def prev_best_reg(
#     wind_drn: WindDirectionBinNames = active_study.provenance.wind_drn,
# ):
#     paths = [
#         make_summary_name(RegTypes.pca_filter, active_study, ki, wind_drn) for ki in best_kids
#     ]
#     d = {k: v for k, v in zip(best_kids, paths)}
#     plot_best_sets(d)  # pyright: ignore[reportArgumentType]
#
#
# @rrun_app.command()
# def prev_best_comp(
#     kid: KernelId = KernelId(kernel="sm", scheme="normal_area_ratio"),
#     wind_drn: WindDirectionBinNames = active_study.provenance.wind_drn,
# ):
#     path = make_summary_name(RegTypes.pca_filter, active_study, kid, wind_drn)
#     get_best_components(path)
#
#
# @rrun_app.command()
# def prev_fexp_compare(
#     kid: KernelId = KernelId(kernel="sm", scheme="normal_area_ratio"),
#     wind_drn: WindDirectionBinNames = active_study.provenance.wind_drn,
# ):
#     ep = active_study.exp_feat
#     sources = FexpxFgraph(
#         FgraphSource(active_study.graph_feat.pca_h5, active_study.graph_feat.case_names, kid),
#         ExplicitFeatureDataPaths(ep.const_features, ep.wdep_features),
#         wind_drn,
#     )
#     summary_path = make_summary_name(RegTypes.pca_filter, active_study, kid, wind_drn)
#     comparison = compare_pcas_explicit_features(sources, summary_path)
