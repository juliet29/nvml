from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import xarray as xr
from xarray.groupers import BinGrouper

from nvml import das, dn
from nvml.qoi.qoi_assess.Ri_edge import FlowGraph
from nvml.utils import Physics


class RiPrep(NamedTuple):
    dyn: xr.DataArray
    ds: xr.Dataset
    U_bins: Any
    T_bins: Any


def prep_Ri_calc(U: xr.DataArray, T: xr.DataArray):

    height = das.window_height
    const = Physics.g * Physics.rho * height
    dyn = const / (T * U**2)

    T_arr = np.array(T.data)
    U_arr = np.array(U.data)

    _, vel_bins = pd.qcut(U_arr, 10, retbins=True)  # pyright: ignore[reportGeneralTypeIssues]
    _, temp_bins = pd.qcut(T_arr, 10, retbins=True)  # pyright: ignore[reportGeneralTypeIssues]

    ds = xr.Dataset({dn.T: T, dn.U: U})
    return RiPrep(dyn, ds, U_bins=vel_bins, T_bins=temp_bins)


def calc_plan_Ri(graph: FlowGraph, rp: RiPrep):
    plan_avg_temp = (
        xr.Dataset(
            {
                i.name: i.data.temperature.drop_vars(dn.space_name)
                for i in graph.zone_nodes
            }
        )
        .to_array(dim=dn.space_name)
        .mean(dim=dn.space_name)
    )

    dT = rp.ds.T - plan_avg_temp
    Ri = rp.dyn * dT

    ds = rp.ds.assign({dn.Ri: Ri, dn.dT: dT})
    dsg = ds.groupby(
        U=BinGrouper(bins=rp.U_bins, include_lowest=True),
        T=BinGrouper(bins=rp.T_bins, include_lowest=True),
    ).median()
    return dsg
