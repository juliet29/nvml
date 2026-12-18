from cyclopts import App

from nvml.fexp.corr import find_uncorr_blocks
from nvml.fexp.data.make_fexp_data import ExplicitFeaturesDatasetMaker
from nvml.fexp.interfaces import FexpSource
from nvml.fexp.viz.all_figs import FexpFigs, FexpFigureSet
from nvml.xr_helpers import WindDirectionBinNames
from p2._settings import settings
from p2._utils import make_fexp_paths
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
    njobs: int = 28,
):
    rd = ExplicitFeaturesDatasetMaker(
        acp.graph_cfg,
        make_fexp_paths(acp),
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
    FexpFigureSet(make_fexp_paths(acp), output_path, wind_drn).generate(only)


@fexp_app.command()
def prev_uncorr_blocks(
    wind_dir: WindDirectionBinNames = "N",  # TODO: fix with das
):
    from ptpython.repl import embed  # noqa

    res = find_uncorr_blocks(
        FexpSource(make_fexp_paths(acp), wind_dir), tau=0.6, show=True
    )

    embed(globals(), locals(), vi_mode=True)


@fexp_app.command()
def prev_figs(
    wind_drn: WindDirectionBinNames = "N",  # TODO: fix with das
):

    output_path = settings.path_to_temp / "fexp"
    fs = FexpFigureSet(make_fexp_paths(acp), output_path, wind_drn)
    ops = FexpFigs
    figs = {ops.feat_distrib}
    fs.generate(only=frozenset(figs))
    # res = fs.feat_distrib()
    # save_mpl_fig(res, output_path)
