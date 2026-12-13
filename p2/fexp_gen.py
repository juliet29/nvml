from cyclopts import App

from nvml.fexp.make_fexp.make_reg_data import RegDatasetMaker
from nvml.fexp.viz.all_figs import FexpFigs, FexpFigureSet
from nvml.rprep.collate import RegDataPaths
from nvml.xr_helpers import WindDirectionBinNames
from p2._settings import settings
from p2.paths.active_paths import acp
from p2.paths.out_paths import FigurePaths

fexp_app = App(
    name="fexp",
    help="Explicit features data and figure generation",
)


@fexp_app.command()
def make_dataset(
    true_run: bool = False,
    save: bool = False,
    njobs: int = 5,
):
    exp_paths = acp.exp_feat

    rd = RegDatasetMaker(
        acp.graph_cfg,
        # TODO: this should use reg data paths..
        wdep_path=exp_paths.wdep_features,
        const_path=exp_paths.const_features,
        true_run=true_run,
        save=save,
        njobs=njobs,
    )
    rd.run()


@fexp_app.command()
def make_figs(
    wind_drn: WindDirectionBinNames = "N", only: frozenset[FexpFigs] = frozenset()
):  # TODO: Active Settings default for wind dir, profile
    output_path = settings.path_to_figures / FigurePaths.fexp

    ep = acp.exp_feat
    rdp = RegDataPaths(ep.const_features, ep.wdep_features)
    FexpFigureSet(rdp, wind_drn, output_path).generate(only)

    pass
