from functools import lru_cache
from pathlib import Path

import polars as pl
from loguru import logger
from plyze.qoi.xarray_helpers import CardinalNameLiteral

from nvml.cases.case_config import Heights, MakeConfig
from nvml.cases.spec import read_spec
from p2._settings import settings
from p2.paths.case_config.case_50 import case_names_50


class FlowGraphs:
    base = settings.path_to_data / "flow_graphs"


def make_base(eplus: str, scale: str, orientation: CardinalNameLiteral) -> str:
    return f"msd_{eplus}_{scale}_{orientation.lower()}"


def graph_store(eplus: str, scale: str, orientation: CardinalNameLiteral) -> Path:
    return FlowGraphs.base / make_base(eplus, scale, orientation)


EPLUS_SOURCES: dict[tuple[str, CardinalNameLiteral], Path] = {
    ("v1", "SOUTH"): settings.msd_eplus_v1_south,
    ("v2", "SOUTH"): settings.msd_eplus_v2_south,
    ("v3", "SOUTH"): settings.msd_eplus_v3_south,
    ("v3", "EAST"): settings.msd_eplus_v3_east,
}

CASE_SETS: dict[tuple[str, str], list[str]] = {
    ("v1", "n1"): ["100268"],
    ("v1", "n3"): ["100268", "100275", "100306"],
    ("v1", "n50"): case_names_50,
}


ROOM_HEIGHT = 3  # m
DEFAULT_HEIGHTS = Heights(ROOM_HEIGHT, window=ROOM_HEIGHT * 0.5, door=ROOM_HEIGHT * 0.7)


@lru_cache
def config_for(
    eplus: str, scale: str, orientation: CardinalNameLiteral = "SOUTH"
) -> MakeConfig:
    source = EPLUS_SOURCES[(eplus, orientation)]
    if scale == "full":
        cases_file = source / settings.case_names_file
        case_names = (
            pl.read_csv(cases_file, has_header=False)
            .to_series()
            .cast(pl.String)
            .to_list()
        )
    else:
        case_names = CASE_SETS[(eplus, scale)]
    data_store = graph_store(eplus, scale, orientation)
    sql_file_name = "results/eplusout.sql" if eplus == "v2" else "eplusout.sql"
    sql_file_name = "eplusout.sql" if eplus == "v1" else "results/eplusout.sql"

    spec = read_spec(source, settings.spec_file)
    if spec is None:
        resolved_orientation = orientation
        heights = DEFAULT_HEIGHTS
    else:
        if spec.orientation != orientation:
            raise ValueError(
                f"spec.json goal_direction {spec.orientation} != selected orientation {orientation} at {source}"
            )
        if scale == "full" and spec.n_succeeded != len(case_names):
            logger.warning(
                f"spec.json n_succeeded {spec.n_succeeded} != {len(case_names)} case names at {source}"
            )
        resolved_orientation = spec.orientation
        heights = spec.heights

    return MakeConfig(
        eplus_model_source=source,
        case_names=case_names,
        data_store=data_store,
        sql_file_name=sql_file_name,
        orientation=resolved_orientation,
        heights=heights,
    )
