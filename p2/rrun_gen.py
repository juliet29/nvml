import polars as pl
from cyclopts import App
from loguru import logger

from nvml import dn
from nvml.constants import QOINames
from nvml.flearn.interfaces import KernelId
from nvml.rrun.best_model import save_best_model
from nvml.rrun.fexp.indoor_reg import indoor_reg_with_coeffs
from nvml.rrun.fexp.reg import (
    best_model_reg_with_coeffs_all_drns,
    feature_filter_reg,
    top_parsimony_reg,
)
from nvml.rrun.pca.reg import pca_best_fexp_reg, pca_filtering_reg
from nvml.rrun.registry import Entry
from nvml.rrun.registry import RegressionRegisty as rr
from nvml.rrun.viz.all_figs import (
    DataItem,
    PcaCell,
    RrunArtifacts,
    RrunArtifactSet,
    RrunData,
)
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


def make_fig_data(acy: ActiveStudy, wind_drn) -> RrunData:
    def item(entry: Entry, qoi: str, wind_drn: str, orientation=None):
        ac = acy._replace(orientation=orientation) if orientation else acy
        return DataItem(ac.utils.reg_path(entry, qoi, wind_drn)[0])

    eh = rr.fexp
    return RrunData(
        fexp_powerset=item(eh.parsimony, dn.intake, wind_drn),
        fexp_coeffs_S=item(eh.best_model_coeffs, dn.intake, "ALL"),
        fexp_coeffs_E=item(eh.best_model_coeffs, dn.intake, "ALL", "EAST"),
        indoor_coeffs=item(eh.indoor_coeffs, dn.indoor_quality, wind_drn),
    )


def make_pca_cell(kid: KernelId, wind_drn) -> PcaCell:
    summary_path, _ = acy.utils.reg_path(rr.pca.fexp_pca, dn.intake, wind_drn, kid)
    return PcaCell(kid, DataItem(summary_path), acy.utils.qoi_x_both(kid, wind_drn))


# -------------------------------------------------------
### --------------  GENERATE ARTIFACTS  -----------------------
# -------------------------------------------------------


@rrun_app.command()
def do_pca_filter_reg(
    test: bool = False,
    qoi: QOINames = dn.intake,
    kid: KernelId = KernelId(kernel="sm", scheme="normal_area_ratio"),
    wind_drn: WindDirectionBinNames = acy.provenance.wind_drn,
):

    logger.info(f"Starting PCA regressions for {kid.get_name()}")
    src = acy.utils.qoi_x_fgraph(kid, wind_drn)
    corr_path = acy.graph_feat_paths.correlated_pcas(*kid.as_tuple, test=False)
    out_path, out_spec = acy.utils.reg_path(rr.pca.filtering, qoi, wind_drn, kid)

    pca_filtering_reg(src, qoi, corr_path, out_path, test=test)
    out_spec.write_spec(out_path)


@rrun_app.command()
def do_pca_fexp_reg(
    test: bool = True,
    qoi: QOINames = dn.intake,
    kid: KernelId = KernelId(kernel="sm", scheme="normal_area_ratio"),
    wind_drn: WindDirectionBinNames = acy.provenance.wind_drn,
):
    # NOTE: expensive -> ~ 3k+ regressions

    src = acy.utils.qoi_x_both(kid, wind_drn)
    filtering_reg_path, _ = acy.utils.reg_path(rr.pca.filtering, qoi, wind_drn, kid)
    bm_path = acy.utils.best_model_ref_path(qoi)
    out_path, out_spec = acy.utils.reg_path(rr.pca.fexp_pca, qoi, wind_drn, kid)

    pr = acy.provenance
    params = {
        "tau": pr.explicit_feature_max_corr,
        "min_len": pr.pca_fexp_min_support,
        "max_len": pr.pca_fexp_max_support,
    }

    pca_best_fexp_reg(
        src, qoi, filtering_reg_path, bm_path, out_path, **params, test=test
    )
    if not test:
        out_spec.write_spec(out_path)


@rrun_app.command()
def do_fexp_reg(
    test: bool = False,
    qoi: QOINames = dn.intake,
    wind_drn: WindDirectionBinNames = acy.provenance.wind_drn,
):

    src = acy.utils.qoi_x_fexp(wind_drn)
    out_path, spec = acy.utils.reg_path(rr.fexp.top_features, qoi, wind_drn)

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
def do_fexp_parsimony_reg(
    test: bool = False,
    qoi: QOINames = dn.intake,
    wind_drn: WindDirectionBinNames = acy.provenance.wind_drn,
):

    dep_path, out_path, out_spec = acy.utils.in_out_paths(
        rr.fexp.top_features,
        rr.fexp.parsimony,
        qoi,
        wind_drn,
    )
    src = acy.utils.qoi_x_fexp(wind_drn)

    top_parsimony_reg(qoi, src, dep_path, out_path, test=test)
    if not test:
        out_spec.write_spec(out_path)


@rrun_app.command()
def make_best_model(
    qoi: QOINames = dn.intake,
    wind_drn: WindDirectionBinNames = "N",
):

    dep_path, out_path, out_spec = acy.utils.in_out_paths(
        rr.fexp.parsimony, rr.fexp.best_model_selection, qoi, wind_drn
    )
    save_best_model(dep_path, out_path, acy.provenance.parsimony_criterion)
    out_spec.write_spec(out_path)


@rrun_app.command()
def make_best_model_coeffs(
    qoi: QOINames = dn.intake,
):
    dep_path = acy.utils.best_model_ref_path(qoi)
    fexp_paths = acy.utils.make_fexp_paths()
    qoi_path = acy.qoi_paths.dataset
    out_path, out_spec = acy.utils.reg_path(rr.fexp.best_model_coeffs, qoi, "ALL")

    best_model_reg_with_coeffs_all_drns(qoi, fexp_paths, qoi_path, dep_path, out_path)
    out_spec.write_spec(out_path)


@rrun_app.command()
def make_indoor_reg_coeffs(wind_drn: WindDirectionBinNames = acy.provenance.wind_drn):
    src = acy.utils.qoi_x_fexp(wind_drn)
    out_path, out_spec = acy.utils.reg_path(
        rr.fexp.indoor_coeffs, dn.indoor_quality, wind_drn
    )

    indoor_reg_with_coeffs(src, out_path, acy.provenance.indoor_intake_threshold)
    out_spec.write_spec(out_path)


@rrun_app.command()
def make_figs(
    wind_drn: WindDirectionBinNames = "N",
    kid: KernelId = KernelId("sm", "int_ext"),
    compare_kid: KernelId = KernelId("wl", "int_ext"),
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
        src=acy.utils.qoi_x_fexp(wind_drn),
        pca_cells=[make_pca_cell(kid, wind_drn), make_pca_cell(compare_kid, wind_drn)],
        random_state=acy.provenance.random_state,
        indoor_intake_threshold=acy.provenance.indoor_intake_threshold,
    ).generate(only)


# -------------------------------------------------------
### --------------  EPHERMERAL  -----------------------
# -------------------------------------------------------


@rrun_app.command()
def prev_figs(
    wind_drn: WindDirectionBinNames = "N",
    kid: KernelId = KernelId("sm", "int_ext"),
    compare_kid: KernelId = KernelId("wl", "int_ext"),
):
    output_path = settings.path_to_temp / "rrun"

    data = make_fig_data(acy, wind_drn)
    fs = RrunArtifactSet(
        output_path,
        data,
        profile=settings.figure_profile,
        cfg=acy.graph_cfg,
        wind_drn=wind_drn,
        src=acy.utils.qoi_x_fexp(wind_drn),
        pca_cells=[make_pca_cell(kid, wind_drn), make_pca_cell(compare_kid, wind_drn)],
        random_state=acy.provenance.random_state,
        indoor_intake_threshold=acy.provenance.indoor_intake_threshold,
    )
    figs = {RrunArtifacts.indoor_odds}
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
