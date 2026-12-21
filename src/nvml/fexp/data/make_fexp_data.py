from typing import Any

import polars as pl
from loguru import logger
from plan2eplus.ezcase.ez import EZ
from utils4plans.computation.loops2 import DatasetMaker
from utils4plans.io import make_dir

from nvml.cases.case_config import MakeConfig
from nvml.fexp.data.gather import gather_constant_data, gather_wind_dependent_data
from nvml.fexp.interfaces import ExplicitFeatureDataPaths
from nvml.io import get_ambient_ds_from_cfg, read_graph


class ExplicitFeaturesDatasetMaker(DatasetMaker):  # rename -> explicit features..
    def __init__(
        self,
        cfg: MakeConfig,
        rdp: ExplicitFeatureDataPaths,
        true_run: bool = False,
        save: bool = False,
        njobs: int = 3,
        test_rng: tuple[int, int] = (0, 5),
    ) -> None:
        self.cfg = cfg
        file_name = ""
        super().__init__(cfg, rdp.wind_dep, file_name, true_run, save, njobs, test_rng)
        self.ambient_ds = get_ambient_ds_from_cfg(self.cfg)
        self.wdep_path = rdp.wind_dep
        self.const_path = rdp.constants

    def process_fx(self, obj: None | Any = None, ix: int = 0):
        case_name = self.cfg.get_one_case(ix)
        try:
            G = read_graph(self.cfg.get_one_graph_path(ix))
            if not G:
                logger.critical(f"No graph for {case_name}, skipping..")
                return None

            ez_case = EZ(self.cfg.get_one_case_data(ix).idf)

            wdf = gather_wind_dependent_data(ez_case, G, case_name)
            cd = gather_constant_data(G, case_name)

        except Exception as e:
            logger.critical(f"Issue for {case_name}: {e}")
            return None

        return (wdf, cd)

    def agglom_fx(self, entries: list[tuple[pl.DataFrame, dict]]):
        logger.info("Agglomerating data!")
        wdfs = [i[0] for i in entries]
        cds = [i[1] for i in entries]

        wind_dep_df = pl.concat(wdfs, how="vertical_relaxed")
        constant_df = pl.DataFrame(cds)
        return (wind_dep_df, constant_df)

    def save_fx(self, df_pair: tuple[pl.DataFrame, pl.DataFrame]):
        logger.info("Starting to save")
        wdf, cd = df_pair
        make_dir(self.wdep_path)
        wdf.write_parquet(self.wdep_path)
        make_dir(self.const_path)
        cd.write_parquet(self.const_path)

        logger.success("Saved regression data!")


# rename ExplicitFeaturesDatasetMaker + drop the "" file_name placeholder passed to super
# validate saved cols against dfc.get_features() so the registry + data stay in sync
# next: const + wind_dep feed FexpxFgraph for the pca-vs-explicit comparison
