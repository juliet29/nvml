import polars as pl
from cyclopts import App
from loguru import logger

from nvml import dn
from nvml.constants import QOINames
from nvml.fexp.interfaces import FexpSource
from nvml.flearn.interfaces import KernelId
from nvml.rprep.col2 import FgraphSource, QOIxFexp, QOIxFgraph
from nvml.rrun.best_model import save_best_model
from nvml.rrun.fexp.indoor_reg import indoor_reg_with_coeffs
from nvml.rrun.fexp.reg import (
    best_model_reg_with_coeffs_all_drns,
    feature_filter_reg,
    top_parsimony_reg,
)
from nvml.rrun.registry import Entry
from nvml.rrun.registry import RegressionRegisty as rr
from nvml.rrun.viz.all_figs import DataItem, RrunArtifacts, RrunArtifactSet, RrunData
from nvml.rrun.viz.viz_fexp_parsimony import plot_top_parsimony
from nvml.xr_helpers import WindDirectionBinNames
from p2._active_study import ActiveStudy
from p2._active_study import active_study as acy
from p2._settings import settings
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


def make_in_out_paths(
    acy: ActiveStudy,
    in_: Entry,
    out: Entry,
    qoi,
    wind_drn,
):

    def m(e: Entry):
        rps = acy.regression_paths.reg_result
        s = acy.reg_spec(e, qoi, wind_drn)
        return rps(*s.file_name_components), s

    in_path, _ = m(in_)
    out_path, out_spec = m(out)
    return in_path, out_path, out_spec


def make_src(
    acy: ActiveStudy,
    wind_drn: WindDirectionBinNames,
):

    return QOIxFexp(
        fexp=FexpSource(acy.utils.make_fexp_paths(), wind_drn),
        qoi_path=acy.qoi_paths.dataset,
    )


def make_fig_data(acy: ActiveStudy, wind_drn) -> RrunData:
    def item(entry: Entry, qoi: str, wind_drn: str, orientation=None):
        ac = acy._replace(orientation=orientation) if orientation else acy
        spec = ac.reg_spec(entry, qoi, wind_drn)
        return DataItem(ac.regression_paths.reg_result(*spec.file_name_components))

    eh = rr.fexp
    return RrunData(
        fexp_powerset=item(eh.parsimony, dn.intake, wind_drn),
        fexp_coeffs_S=item(eh.best_model_coeffs, dn.intake, "ALL"),
        fexp_coeffs_E=item(eh.best_model_coeffs, dn.intake, "ALL", "EAST"),
        indoor_coeffs=item(eh.indoor_coeffs, dn.indoor_quality, wind_drn),
    )


# -------------------------------------------------------
### --------------  GENERATE ARTIFACTS  -----------------------
# -------------------------------------------------------


@rrun_app.command()
def trial_pca_reg(
    test: bool = False,
    qoi: QOINames = dn.intake,
    kid: KernelId = KernelId(kernel="sm", scheme="normal_area_ratio"),
    wind_drn: WindDirectionBinNames = acy.provenance.wind_drn,
):

    logger.info(f"Starting PCA regressions for {kid.get_name()}")
    sources = QOIxFgraph(
        FgraphSource(
            acy.graph_feat_paths.pca_h5,
            acy.graph_feat_paths.case_names,
            kid,
        ),
        acy.qoi_paths.dataset,
        wind_drn,
    )
    corr_path = acy.graph_feat_paths.correlated_pcas(*kid.as_tuple, test=False)
    # TODO: fix  how out_path is made
    # out_path, out_spec = make_summary_name(qoi, RegTypes.pca_filter, acy, wind_drn, kid)

    # pc_filter_reg(sources, qoi, corr_path, out_path, test=not true_run)


@rrun_app.command()
def trial_fexp_reg(
    test: bool = False,
    qoi: QOINames = dn.intake,
    wind_drn: WindDirectionBinNames = acy.provenance.wind_drn,
):

    src = make_src(acy, wind_drn)
    spec = acy.reg_spec(rr.fexp.top_features, qoi, wind_drn)
    out_path = acy.regression_paths.reg_result(*spec.file_name_components)

    feature_filter_reg(
        qoi,
        src,
        out_path,
        tau=acy.provenance.explicit_feature_max_corr,
        test=test,
    )
    if not test:
        spec.write_spec(out_path)


@rrun_app.command()
def trial_fexp_parsimony_reg(
    test: bool = False,
    qoi: QOINames = dn.intake,
    wind_drn: WindDirectionBinNames = acy.provenance.wind_drn,
):

    dep_path, out_path, out_spec = make_in_out_paths(
        acy,
        rr.fexp.top_features,
        rr.fexp.parsimony,
        qoi,
        wind_drn,
    )
    src = make_src(acy, wind_drn)

    top_parsimony_reg(qoi, src, dep_path, out_path, test=test)
    if not test:
        out_spec.write_spec(out_path)


@rrun_app.command()
def make_best_model(
    qoi: QOINames = dn.intake,
    wind_drn: WindDirectionBinNames = "N",
):

    dep_path, out_path, out_spec = make_in_out_paths(
        acy, rr.fexp.parsimony, rr.fexp.best_model_selection, qoi, wind_drn
    )
    save_best_model(dep_path, out_path, acy.provenance.parsimony_criterion)
    out_spec.write_spec(out_path)


@rrun_app.command()
def make_best_model_coeffs(
    qoi: QOINames = dn.intake,
):
    pr = acy.provenance
    ref_orientation = pr.best_model_reference_orientation
    ref_wind_drn = pr.best_model_reference_wind_drn

    # in dep_path is based on the N wind drn at the reference orientation s = acy.reg_spec(in_, )
    in_ = rr.fexp.best_model_selection
    ref_study = acy._replace(orientation=ref_orientation)
    dep_spec = ref_study.reg_spec(in_, qoi, ref_wind_drn)
    dep_path = ref_study.regression_paths.reg_result(*dep_spec.file_name_components)

    # explicit features calcualted relateive to current orienation
    fexp_paths = acy.utils.make_fexp_paths()
    qoi_path = acy.qoi_paths.dataset

    # out path
    out = rr.fexp.best_model_coeffs
    out_spec = acy.reg_spec(out, qoi, "ALL")
    out_path = acy.regression_paths.reg_result(*out_spec.file_name_components)

    best_model_reg_with_coeffs_all_drns(qoi, fexp_paths, qoi_path, dep_path, out_path)
    out_spec.write_spec(out_path)


@rrun_app.command()
def make_indoor_reg_coeffs(wind_drn: WindDirectionBinNames = acy.provenance.wind_drn):
    src = make_src(acy, wind_drn)

    out = rr.fexp.indoor_coeffs
    out_spec = acy.reg_spec(out, dn.indoor_quality, wind_drn)
    out_path = acy.regression_paths.reg_result(*out_spec.file_name_components)

    indoor_reg_with_coeffs(src, out_path, acy.provenance.indoor_intake_threshold)
    out_spec.write_spec(out_path)


@rrun_app.command()
def make_figs(
    wind_drn: WindDirectionBinNames = "N",
    only: frozenset[RrunArtifacts] = frozenset(),
):

    output_path = settings.path_to_figures / FigurePaths.rrun
    data = make_fig_data(acy, wind_drn)

    RrunArtifactSet(
        output_path,
        data,
        profile=settings.figure_profile,
        cfg=acy.graph_cfg,
        wind_drn=wind_drn,
        src=make_src(acy, wind_drn),
    ).generate(only)


# -------------------------------------------------------
### --------------  EPHERMERAL  -----------------------
# -------------------------------------------------------


@rrun_app.command()
def prev_figs(
    wind_drn: WindDirectionBinNames = "N",
):
    output_path = settings.path_to_temp / "rrun"

    data = make_fig_data(acy, wind_drn)
    fs = RrunArtifactSet(
        output_path,
        data,
        profile=settings.figure_profile,
        cfg=acy.graph_cfg,
        wind_drn=wind_drn,
        src=make_src(acy, wind_drn),
    )
    figs = {RrunArtifacts.indoor_plans}
    fs.generate(only=frozenset(figs))


### --- explicit features tests -------


@rrun_app.command()
def study_filter_reg():

    wind_drn = "N"
    qoi = dn.intake
    # lacp = acy._replace(regression_selection="v1", qois_selection="v1")

    # out_path, out_spec = make_summary_name(qoi, RegTypes.fexp_top_powerset, acy, wind_drn)
    out_path = settings.path_to_temp / "regs" / "fexp_filter.parquet"

    df = pl.read_parquet(out_path)
    plot_top_parsimony(df)
    pass


# @rrun_app.command()
# def prev_powerset_fexp():
#
#     wind_drn = "N"
#     qoi = dn.intake
#     lacp = acy._replace(regression_selection="v1", qois_selection="v1")
#
#     out_path, out_spec = make_summary_name(
#         qoi, RegTypes.fexp_top_powerset, lacp, wind_drn
#     )
#     df = pl.read_parquet(out_path)
#     plot_top_parsimony(df)
#     pass
#

### --- PCA tests -------


# @rrun_app.command()
# def prev_best_reg(
#     wind_drn: WindDirectionBinNames = acy.provenance.wind_drn,
# ):
#     paths = [
#         make_summary_name(RegTypes.pca_filter, acy, ki, wind_drn) for ki in best_kids
#     ]
#     d = {k: v for k, v in zip(best_kids, paths)}
#     plot_best_sets(d)  # pyright: ignore[reportArgumentType]
#
#
# @rrun_app.command()
# def prev_best_comp(
#     kid: KernelId = KernelId(kernel="sm", scheme="normal_area_ratio"),
#     wind_drn: WindDirectionBinNames = acy.provenance.wind_drn,
# ):
#     path = make_summary_name(RegTypes.pca_filter, acy, kid, wind_drn)
#     get_best_components(path)
#
#
# @rrun_app.command()
# def prev_fexp_compare(
#     kid: KernelId = KernelId(kernel="sm", scheme="normal_area_ratio"),
#     wind_drn: WindDirectionBinNames = acy.provenance.wind_drn,
# ):
#     ep = acy.exp_feat
#     sources = FexpxFgraph(
#         FgraphSource(acy.graph_feat.pca_h5, acy.graph_feat.case_names, kid),
#         ExplicitFeatureDataPaths(ep.const_features, ep.wdep_features),
#         wind_drn,
#     )
#     summary_path = make_summary_name(RegTypes.pca_filter, acy, kid, wind_drn)
#     comparison = compare_pcas_explicit_features(sources, summary_path)
