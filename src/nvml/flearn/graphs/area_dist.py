from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from loguru import logger
from plyze.flow_graph.interfaces import FlowGraph
from utils4plans.computation.loops2 import DatasetMaker
from utils4plans.io import make_dir

from nvml import dn
from nvml.cases.case_config import MakeConfig
from nvml.io import read_graph


def make_case_df(G: FlowGraph, case_name: str):
    areas = np.array([i.data.area for i in G.zone_nodes])
    sum_area = np.sum(areas)
    normalized_areas = areas / sum_area
    d = {
        dn.space_name: [i.name for i in G.zone_nodes],
        dn.normalized_area: normalized_areas,
    }
    df = pl.DataFrame(d).insert_column(0, pl.lit(case_name).alias(dn.case_name))
    return df


def add_labels_to_case_df(path: Path, out_path: Path):
    df = pl.read_parquet(path).with_columns(
        pl.col(dn.normalized_area).qcut(4, labels=["1", "2", "3", "4"]).alias(dn.label)
    )
    make_dir(out_path)
    df.write_parquet(out_path)
    logger.success(f"wrote labels to {out_path}")
    return


class NormalizedAreasDatasetMaker(DatasetMaker):
    def __init__(
        self,
        cfg: MakeConfig,
        dir_path: Path,
        file_name: str = "",
        true_run: bool = False,
        save: bool = False,
        njobs: int = 3,
        test_rng: tuple[int, int] = (0, 5),
    ) -> None:
        self.cfg = cfg
        super().__init__(cfg, dir_path, file_name, true_run, save, njobs, test_rng)

    def process_fx(self, obj: None | Any = None, ix: int = 0):
        path = self.cfg.get_one_graph_path(ix)
        case_name = self.cfg.get_one_case(ix)
        try:
            flow_graph = read_graph(path)
            if not flow_graph:
                return None

            return make_case_df(flow_graph, case_name)

        except Exception as e:
            logger.critical(f"Issue proccessing {ix}:{case_name} -- {e}")

    def agglom_fx(self, dfs: list[pl.DataFrame]):
        logger.info("Agglomerating data!")
        self.full_df = pl.concat(dfs)
        logger.debug(self.full_df)
        logger.info("Done agglomerating data!")
        return self.full_df

    def save_fx(self, df: pl.DataFrame):
        make_dir(self.save_path)
        self.full_df.write_parquet(self.save_path)
        logger.success("Saved graphs!")
