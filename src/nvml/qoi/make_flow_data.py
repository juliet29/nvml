from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl
import xarray as xr
from loguru import logger
from utils4plans.computation.loops2 import DatasetMaker
from utils4plans.io import make_dir

from nvml import dn
from nvml.cases.case_config import MakeConfig
from nvml.io import read_graph
from nvml.qoi.defns import calc_flow_qois
from nvml.qoi.qoi_assess.u_crit import filter_pressure_regime
from nvml.xr_helpers import WindDirectionBinNames, wind_sector_as_str


class FlowQOIDatasetMaker(DatasetMaker):
    def __init__(
        self,
        cfg: MakeConfig,
        dir_path: Path,
        u_crit_path: Path,
        quantile: float,
        file_name: str = "",
        true_run: bool = False,
        save: bool = False,
        njobs: int = 3,
        test_rng: tuple[int, int] = (0, 5),
    ) -> None:
        self.cfg = cfg
        super().__init__(cfg, dir_path, file_name, true_run, save, njobs, test_rng)
        self.ambient_ds = filter_pressure_regime(
            self.cfg, u_crit_path, quantile=quantile
        )

    def process_fx(self, obj: None | Any = None, ix: int = 0):
        path = self.cfg.get_one_graph_path(ix)
        case_name = self.cfg.get_one_case(ix)
        try:
            flow_graph = read_graph(path)
            if not flow_graph:
                return None
            flow_qois = calc_flow_qois(flow_graph, self.ambient_ds)
            return flow_qois.assign_coords({dn.case_name: case_name})
        except Exception as e:
            logger.critical(f"Issue proccessing {ix}:{case_name} -- {e}")

    def agglom_fx(self, datasets: list[xr.Dataset]):
        logger.info("Agglomerating data!")
        names = pd.Index(
            [ds.coords[dn.case_name].item() for ds in datasets],
            name=dn.case_name,
        )
        self.ds = xr.concat(datasets, dim=names).pipe(wind_sector_as_str)
        # TODO: save as wind drn, period medians
        return self.ds

    def save_fx(self, ds: xr.Dataset):
        make_dir(self.save_path)
        self.ds.to_netcdf(self.save_path)

        logger.success("Saved graphs!")


@dataclass
class QOIData:
    dataset: xr.Dataset

    def as_dataframe(self):
        return pl.from_pandas(self.dataset.to_dataframe(), include_index=True)

    @classmethod
    def load(cls, path: Path, wind_drn: WindDirectionBinNames | None = None):
        ds = xr.load_dataset(path)
        if not wind_drn:
            # TODO: in future this wil already be grouped
            data = ds.groupby(dn.wind_sector).median(dim=dn.datetime)  # .to_dataframe()
            return cls(data)
        data = ds.sel({dn.wind_sector: wind_drn}).median(dim=dn.datetime)
        return cls(data)
        # comes out as 1 result per case
