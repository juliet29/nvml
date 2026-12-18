import numpy as np
import pandas as pd
import xarray as xr
from ptpython.repl import embed  # noqa
from xarray.groupers import BinGrouper

from nvml import das, dn
from nvml.qoi.qoi_assess.Ri_edge import FlowGraph
from nvml.utils import Physics


class BinNames:
    U_bin = "U_bin"
    T_bin = "T_bin"


def calc_plan_Ri(
    graph: FlowGraph, U: xr.DataArray, T: xr.DataArray
):  # NOTE: this can be sped up for multiple computations.., pull out T/U calcs and groupings..
    height = das.window_height
    const = Physics.g * Physics.rho * height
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

    # plan_avg_temp = xr.Dataset({i: i.data.temperature for i in graph.zone_nodes}).mean(
    #     dim=dn.space_name
    # )  # need to make ds and space average
    dT = T - plan_avg_temp
    Ri = (dT / (T * U**2)) * const

    ds = xr.Dataset({dn.Ri: Ri, dn.T: T, dn.U: U, dn.dT: dT})
    T_arr = np.array(ds.T.data)
    U_arr = np.array(ds.U.data)
    out, temp_bins = pd.qcut(T_arr, 10, retbins=True)
    vout, vel_bins = pd.qcut(U_arr, 10, retbins=True)
    dsg = ds.groupby(
        U=BinGrouper(bins=vel_bins, include_lowest=True),
        T=BinGrouper(bins=temp_bins, include_lowest=True),
    ).median()
    return dsg


def find_plan_u_crit(ds: xr.Dataset, Ri_threshold: float = das.Ri_threshold):
    def find_min_u(ti: xr.Dataset):
        ri = ti[dn.Ri]
        in_threshold = (ri > -Ri_threshold) & (ri < Ri_threshold)
        min_u = ti[BinNames.U_bin].where(in_threshold, drop=True).min().item().left
        return min_u

    embed(globals(), locals(), vi_mode=True)
