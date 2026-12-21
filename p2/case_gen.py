from cyclopts import App

from nvml.cases.make_cases import make_flow_graphs as make_flow_graphs_data
from p2._active_study import active_study as acy

case_app = App(
    name="case",
    help="Generate flow graphs from plan2eplus cases, preview associated figures.",
)


@case_app.command()
def make_flow_graphs(true_run: bool = False, save: bool = False, njobs: int | None = None):
    cfg = acy.graph_cfg
    make_flow_graphs_data(cfg, true_run=true_run, save=save, n_jobs=njobs)
    if save:
        acy.flow_graphs_spec.write_spec(cfg.data_store / "flow_graphs")
