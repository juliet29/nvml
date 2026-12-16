from cyclopts import App

from nvml import dn
from nvml.constants import QOINames
from nvml.flearn.interfaces import KernelId
from nvml.rrun.pca.reg import run_many_reg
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
def prev_best_reg(
    wind_dir: WindDirectionBinNames = "N",  # TODO: fix with das
):
    pass
    kids = [
        KernelId("sm", "normal_area_ratio"),
        KernelId("wl", "normal_area_ratio"),
        KernelId("wl", "int_ext"),
    ]
    paths = [make_summary_name(RegTypes.pca, acp, ki, wind_dir) for ki in kids]
    d = {k: v for k, v in zip(kids, paths)}
    plot_best_sets(d)
