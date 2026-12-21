from pathlib import Path

import xarray as xr
from loguru import logger
from plyze import FlowGraphModel
from plyze.flow_graph.create.main import make_ambient_data
from plyze.flow_graph.interfaces import FlowGraph
from plyze.qoi_flow_graph.zone_data import collate_ambient_data, collate_zone_data
from utils4plans.computation.parallel import parallel_map
from utils4plans.lists import unnest

from nvml.cases.case_config import MakeConfig
from nvml.xr_helpers import add_wind_sector_coord

# PathOrData = Data | str | Path


def read_graph(x: Path | FlowGraph):
    if isinstance(x, Path):
        if not x.exists():
            return None
        return FlowGraphModel.read(x)
    return x


def read_graph_from_cfg(cfg: MakeConfig, ix: int = 0):
    path = cfg.get_one_graph_path(ix)
    return read_graph(path)


def graph_to_ds(x: Path | FlowGraph):
    def handle(x: Path | FlowGraph):
        G = read_graph(x)
        if not G:
            return None
        ds = collate_zone_data(G)
        return ds

    return handle(x)


def get_ambient_data_as_ds(x: Path | xr.Dataset):
    """path is eplusout.sql"""
    if isinstance(x, Path):
        res = make_ambient_data(x)
        return collate_ambient_data(res)
    elif isinstance(x, xr.Dataset):
        # TODO: check that it has the correct properties..
        return x


def get_ambient_ds_from_cfg(cfg: MakeConfig, ix: int = 0):
    res = get_ambient_data_as_ds(cfg.get_one_case_data(ix).sql)
    res = add_wind_sector_coord(res)
    return res


def load_graphs_parallel(
    cfg: MakeConfig,
    n_cases: int | None = None,
    n_jobs: int | None = 15,
    prefer: str | None = None,
    test: bool = True,
):
    if n_cases is None:
        n_cases = len(cfg)
    if test:
        n_cases = 15
    logger.info("Loading graphs")

    def load_one(i: int):
        return cfg.get_one_case(i), read_graph_from_cfg(cfg, ix=i)

    res = parallel_map(
        load_one,
        range(n_cases),
        n_jobs=n_jobs,
        prefer=prefer,
        ordered=True,
        total=n_cases,
        desc="Loading graphs",
    )
    res = [item for item in res if item and item[1]]
    case_names, graphs = unnest(res)
    return case_names, graphs
