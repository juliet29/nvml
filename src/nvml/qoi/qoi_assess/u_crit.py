from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from utils4plans.computation.parallel import parallel_map
from utils4plans.io import make_dir
from utils4plans.lists import unnest

from nvml import dn
from nvml.cases.case_config import MakeConfig
from nvml.io import get_ambient_ds_from_cfg, read_graph_from_cfg
from nvml.qoi.qoi_assess.Ri_plan import calc_plan_Ri, prep_Ri_calc


class Bins:
    U = "U_bins"
    T = "T_bins"


@dataclass(frozen=True)
class UCritStore:
    path: Path

    T_left = "T_left"
    T_right = "T_right"
    T_mid = "T_mid"

    def save(self, da: xr.DataArray):
        t_idx = da.indexes[Bins.T]
        numeric = (
            da.assign_coords(
                {
                    self.T_left: (Bins.T, t_idx.left),
                    self.T_right: (Bins.T, t_idx.right),
                    self.T_mid: (Bins.T, t_idx.mid),
                }
            )
            .drop_indexes(Bins.T)
            .assign_coords({Bins.T: np.arange(len(t_idx))})
        )
        make_dir(self.path)
        numeric.to_netcdf(self.path)

    def load(self) -> xr.DataArray:
        da = xr.open_dataarray(self.path)
        t_idx = pd.IntervalIndex.from_arrays(
            da[self.T_left].values, da[self.T_right].values, closed="right"
        )
        return da.assign_coords({Bins.T: t_idx})


def find_plan_u_crit(ds: xr.Dataset, Ri_threshold: float):
    in_threshold = np.abs(ds[dn.Ri]) < Ri_threshold
    u_mid = xr.DataArray(
        [iv.mid for iv in ds[Bins.U].values],
        dims=[Bins.U],
        coords={Bins.U: ds[Bins.U]},
    )
    u_crit = u_mid.where(in_threshold).min(dim=Bins.U).fillna(u_mid.max())
    return u_crit


def find_many_u_crit(
    cfg: MakeConfig,
    Ri_threshold: float,
    out_path: Path,
    test: bool,
    n_jobs: int | None = None,
):
    ambient_ds = get_ambient_ds_from_cfg(cfg)
    rp = prep_Ri_calc(
        ambient_ds.wind_speed, ambient_ds.t_out, window_height=cfg.heights.window
    )

    n_cases = 15 if test else len(cfg)

    def _compute_one(i: int):
        graph = read_graph_from_cfg(cfg, ix=i)
        if graph is None:
            return None
        return cfg.get_one_case(i), find_plan_u_crit(
            calc_plan_Ri(graph, rp), Ri_threshold
        )

    results = parallel_map(
        _compute_one,
        range(n_cases),
        n_jobs=n_jobs,
        ordered=False,
        total=n_cases,
        desc="creating u_crit for each graph",
    )
    case_names, u_crits = unnest([r for r in results if r])
    da = xr.concat(u_crits, dim=dn.case_name).assign_coords({dn.case_name: case_names})

    UCritStore(out_path).save(da)
    return da


def filter_pressure_regime(cfg: MakeConfig, u_crit_path: Path, quantile: float):
    u_crit_at_temp_decile = UCritStore(u_crit_path).load()
    ambient_ds = get_ambient_ds_from_cfg(cfg)

    # map to expand u_crit from (T_bins. case_names) -> (datetimes)
    t_idx = u_crit_at_temp_decile.indexes[Bins.T]
    t_bin_map = xr.DataArray(
        pd.cut(ambient_ds[dn.t_out].values, bins=t_idx),
        dims=[dn.datetime],
    )
    u_crit_at_all_times = (
        u_crit_at_temp_decile.quantile(quantile, dn.case_name)
        .sel({Bins.T: t_bin_map})
        .reset_coords(drop=True)
    )
    return ambient_ds.where(ambient_ds.wind_speed >= u_crit_at_all_times, drop=True)
