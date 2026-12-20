from cyclopts import App
from ptpython.repl import embed  # noqa

from nvml.fexp.corr import find_uncorr_blocks
from nvml.fexp.data.make_fexp_data import ExplicitFeaturesDatasetMaker
from nvml.fexp.interfaces import FexpSource
from nvml.fexp.viz.all_figs import FexpArtifacts, FexpArtifactSet
from nvml.xr_helpers import WindDirectionBinNames
from p2._settings import settings
from p2._active_study import active_study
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
        active_study.graph_cfg,
        active_study.utils.make_fexp_paths(),
        true_run=true_run,
        save=save,
        njobs=njobs,
    )
    rd.run()


@fexp_app.command()
def make_figs(
    wind_drn: WindDirectionBinNames = "N",
    only: frozenset[FexpArtifacts] = frozenset(),
):
    # TODO: Active Settings default for wind dir, profile
    output_path = settings.path_to_figures / FigurePaths.fexp
    FexpArtifactSet(active_study.utils.make_fexp_paths(), output_path, wind_drn).generate(only)


###### ==== MORE EPHEMERAL ============


@fexp_app.command()
def data_play(
    wind_drn: WindDirectionBinNames = "N",  # TODO: fix with das
):
    df = FexpSource(active_study.utils.make_fexp_paths(), wind_drn).frame()
    embed(globals(), locals(), vi_mode=True)


@fexp_app.command()
def prev_uncorr_blocks(
    wind_drn: WindDirectionBinNames = "N",  # TODO: fix with das
):

    res = find_uncorr_blocks(
        FexpSource(active_study.utils.make_fexp_paths(), wind_drn).frame(),
        tau=active_study.provenance.explicit_feature_max_corr,
        show=True,
    )

    embed(globals(), locals(), vi_mode=True)


@fexp_app.command()
def prev_figs(
    wind_drn: WindDirectionBinNames = "N",  # TODO: fix with das
):

    output_path = settings.path_to_temp / "fexp"
    fs = FexpArtifactSet(active_study.utils.make_fexp_paths(), output_path, wind_drn)
    ops = FexpArtifacts
    figs = {ops.corr_blocks}
    fs.generate(only=frozenset(figs))
    # res = fs.feat_distrib()
    # save_mpl_fig(res, output_path)
