from cyclopts import App
from loguru import logger

from nvml import dn
from nvml.constants import QOINames
from nvml.flearn.interfaces import KernelId
from nvml.rrun.pca.reg import run_many_reg
from nvml.rrun.pca.viz_best import plot_best_components
from nvml.rrun.pca.viz_sets import plot_best_sets
from nvml.xr_helpers import WindDirectionBinNames
from p2._utils import make_summary_name
from p2.paths.active_paths import acp

rrun_app = App(
    name="rrun",
    help="Running regressions - creating summaries, coefficient data, and plots",
)


class RegTypes:
    pca = "pca"


best_kids = [
    KernelId("sm", "normal_area_ratio"),
    KernelId("wl", "normal_area_ratio"),
    KernelId("wl", "int_ext"),
    KernelId("sm", "int_ext"),
]


@rrun_app.command()
def make_many_pca_reg(
    true_run: bool = True,
    qoi: QOINames = dn.intake,  # pyright: ignore[reportArgumentType]
    kid: KernelId = KernelId(kernel="sm", scheme="normal_area_ratio"),
    wind_dir: WindDirectionBinNames = "N",  # TODO: fix with das
):
    qoi_path = acp.qois.dataset

    pca_path = acp.graph_feat.pca_h5
    cases_path = acp.graph_feat.case_names
    corr_path = acp.graph_feat.correlated_pcas(*kid.as_tuple, test=False)

    out_path = make_summary_name(RegTypes.pca, acp, kid, wind_dir)

    run_many_reg(
        qoi, pca_path, qoi_path, cases_path, corr_path, out_path, kid, test=not true_run
    )


@rrun_app.command()
def make_all_pca_reg(
    true_run: bool = True,
    qoi: QOINames = dn.intake,  # pyright: ignore[reportArgumentType]
    wind_dir: WindDirectionBinNames = "N",  # TODO: fix with das
):
    qoi_path = acp.qois.dataset
    pca_path = acp.graph_feat.pca_h5
    cases_path = acp.graph_feat.case_names

    def run_for_kernel(kid: KernelId):
        logger.info(f"Starting PCA regressions for {kid.get_name()}")
        corr_path = acp.graph_feat.correlated_pcas(*kid.as_tuple, test=False)
        out_path = make_summary_name(RegTypes.pca, acp, kid, wind_dir)
        run_many_reg(
            qoi,
            pca_path,
            qoi_path,
            cases_path,
            corr_path,
            out_path,
            kid,
            test=not true_run,
        )

    for kid in best_kids:
        run_for_kernel(kid)


@rrun_app.command()
def prev_best_reg(
    wind_dir: WindDirectionBinNames = "N",  # TODO: fix with das
):
    paths = [make_summary_name(RegTypes.pca, acp, ki, wind_dir) for ki in best_kids]
    d = {k: v for k, v in zip(best_kids, paths)}
    plot_best_sets(d)  # pyright: ignore[reportArgumentType]


@rrun_app.command()
def prev_best_comp(
    kid: KernelId = KernelId(kernel="sm", scheme="normal_area_ratio"),
    wind_dir: WindDirectionBinNames = "N",  # TODO: fix with das
):
    path = make_summary_name(RegTypes.pca, acp, kid, wind_dir)
    plot_best_components(path)
