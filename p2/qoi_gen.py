from cyclopts import App
from loguru import logger

from nvml.qoi.make_flow_data import FlowQOIDatasetMaker
from p2.paths.active_paths import acp

N_JOBS = 5


qois_app = App(
    name="qois",
    help="Generate qoi data based on selected flow graphs in `config.yaml`, preview associated figures",
)


@qois_app.command()
def make(
    true_run: bool = False,
    save: bool = False,
    njobs: int = N_JOBS,
):
    out = acp.qois.dataset
    logger.info(
        f"Making flow QOI dataset (true_run={true_run}, njobs={njobs}) -> {out}"
    )
    fq = FlowQOIDatasetMaker(
        acp.graph_cfg, dir_path=out, true_run=true_run, save=save, njobs=njobs
    )
    fq.run()
