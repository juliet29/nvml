from pathlib import Path
from pprint import pprint
from typing import Any

import joblib
import pandas as pd
import polars as pl
from grakel import Graph as grk_graph
from grakel import graph_from_networkx
from loguru import logger
from plyze.flow_graph.interfaces import FlowGraph
from utils4plans.computation.loops2 import DatasetMaker
from utils4plans.io import make_dir
from utils4plans.lists import unnest

from nvml import dn
from nvml.cases.case_config import MakeConfig
from nvml.flearn.graphs.labels import LabelSchemeNames, LabelTags, try_all_labels
from nvml.io import read_graph

GKDict = dict[LabelSchemeNames, list[grk_graph]]


def mk_grakel(fg: FlowGraph) -> grk_graph:
    g = list(
        graph_from_networkx(
            [fg],
            as_Graph=True,
            node_labels_tag=LabelTags.NODE_LABEL,
            edge_labels_tag=LabelTags.EDGE_LABEL,
        )
    )[0]
    assert isinstance(g, grk_graph)
    return g


def partition_label_df(path: Path) -> dict[tuple[str], pl.DataFrame]:
    return pl.read_parquet(path).partition_by(dn.case_name, as_dict=True)


def get_partition(case_name: str, partitions: dict[tuple[str], pl.DataFrame]):
    try:
        return partitions[(case_name,)]
    except KeyError:
        return None


class ManyLabelsGklDatasetMaker(DatasetMaker):
    def __init__(
        self,
        cfg: MakeConfig,
        dir_path: Path,
        label_path: Path,
        case_path: Path,
        file_name: str = "",
        true_run: bool = False,
        save: bool = False,
        njobs: int = 3,
        test_rng: tuple[int, int] = (0, 5),
    ) -> None:
        self.cfg = cfg
        self.label_partitions = partition_label_df(label_path)
        self.case_path = case_path

        super().__init__(cfg, dir_path, file_name, true_run, save, njobs, test_rng)

    def process_fx(self, obj: None | Any = None, ix: int = 0):
        path = self.cfg.get_one_graph_path(ix)
        case_name = self.cfg.get_one_case(ix)
        try:
            flow_graph = read_graph(path)
            if not flow_graph:
                return None

            sub_df = get_partition(case_name, self.label_partitions)
            if sub_df is None:
                return None
            label_dict = try_all_labels(flow_graph, sub_df)
            gk_label_dict = {k: mk_grakel(v) for k, v in label_dict.items()}

            if not self.true_run and ix == 0:
                for k, v in gk_label_dict.items():
                    print(f"\n========= {k}:\n")
                    pprint(v)

            return case_name, gk_label_dict

        except Exception as e:
            logger.critical(f"Issue proccessing {ix}:{case_name} -- {e}")

    def agglom_fx(
        self,
        cases_and_labeled_graphs: list[tuple[str, dict[LabelSchemeNames, grk_graph]]],
    ):
        logger.info("Agglomerating data!")
        self.case_names, labeled_graphs = unnest(cases_and_labeled_graphs)

        self.graph_dict: GKDict = pd.DataFrame(labeled_graphs).to_dict(orient="list")
        return self.graph_dict

    def save_fx(self, gd: dict):
        make_dir(self.save_path)
        joblib.dump(self.graph_dict, self.save_path)
        logger.success("Saved graphs!")
        logger.debug(len(self.case_names))

        make_dir(self.case_path)
        pl.DataFrame({dn.case_name: self.case_names}).write_parquet(self.case_path)
        logger.success("Saved case names!")
