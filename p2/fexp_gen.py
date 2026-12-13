from cyclopts import App

from nvml.fexp.data.interfaces import RegDataPaths
from nvml.fexp.data.make_reg_data import RegDatasetMaker
from nvml.fexp.viz.all_figs import FexpFigs, FexpFigureSet
from nvml.xr_helpers import WindDirectionBinNames
from p2._settings import settings
from p2.paths.active_paths import acp
from p2.paths.out_paths import FigurePaths

fexp_app = App(
    name="fexp",
    help="Explicit features data and figure generation",
)


def make_rdp():
    ep = acp.exp_feat
    return RegDataPaths(ep.const_features, ep.wdep_features)


@fexp_app.command()
def make_dataset(
    true_run: bool = False,
    save: bool = False,
    njobs: int = 5,
):
    rd = RegDatasetMaker(
        acp.graph_cfg,
        make_rdp(),
        true_run=true_run,
        save=save,
        njobs=njobs,
    )
    rd.run()


@fexp_app.command()
def make_figs(
    wind_drn: WindDirectionBinNames = "N", only: frozenset[FexpFigs] = frozenset()
):
    # TODO: Active Settings default for wind dir, profile
    output_path = settings.path_to_figures / FigurePaths.fexp
    FexpFigureSet(make_rdp(), wind_drn, output_path).generate(only)
