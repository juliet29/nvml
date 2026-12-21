from loguru import logger
from plyze import FlowGraphModel
from plyze.flow_graph.create.main import make_flow_graph
from utils4plans.computation.parallel import parallel_map

from nvml.cases.case_config import MakeConfig


def make_flow_graphs(
    cfg: MakeConfig,
    true_run: bool = False,
    save: bool = False,
    n_jobs: int | None = None,
) -> list[str]:
    case_names = cfg.case_names if true_run else cfg.case_names[:5]

    def build_and_write(case_name: str) -> tuple[str, str | None]:
        try:
            case_data = cfg.make_case_data(case_name)
            flow_graph = make_flow_graph(case_data, cfg.cardinal_expansion_factor)
            if save:
                FlowGraphModel.write(
                    flow_graph, cfg.make_graph_path(case_name), cfg.data_folder_name
                )
            return case_name, None
        except Exception as e:
            return case_name, str(e)

    results = parallel_map(build_and_write, case_names, n_jobs=n_jobs, desc="Making flow graphs")
    made = [case_name for case_name, error in results if error is None]
    for case_name, error in results:
        if error is not None:
            logger.critical(f"Issue processing {case_name} -- {error}")
    logger.success(f"built {len(made)}/{len(case_names)} flow graphs")
    return made
