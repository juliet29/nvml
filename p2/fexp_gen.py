from cyclopts import App

from nvml.fexp.make_fexp.make_reg_data import RegDatasetMaker
from p2.paths.active_paths import acp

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
        wdep_path=exp_paths.wdep_features,
        const_path=exp_paths.const_features,
        true_run=true_run,
        save=save,
        njobs=njobs,
    )
    rd.run()
    pass
