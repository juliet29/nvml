from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import xarray as xr
from ptpython.repl import embed  # noqa
from xarray.groupers import BinGrouper

from nvml import das, dn
from nvml.qoi.qoi_assess.Ri_edge import FlowGraph
from nvml.utils import Physics


class Bins:
    U = "U_bins"
    T = "T_bins"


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

    _, temp_bins = pd.qcut(T_arr, 10, retbins=True)  # pyright: ignore[reportGeneralTypeIssues]
    _, vel_bins = pd.qcut(U_arr, 10, retbins=True)  # pyright: ignore[reportGeneralTypeIssues]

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

    # embed(globals(), locals(), vi_mode=True)
    # .median()
    return dsg


def find_plan_u_crit(ds: xr.Dataset, Ri_threshold: float = das.Ri_threshold):
    in_threshold = np.abs(ds[dn.Ri]) < Ri_threshold
    u_mid = xr.DataArray(
        [iv.mid for iv in ds[Bins.U].values],
        dims=[Bins.U],
        coords={Bins.U: ds[Bins.U]},
    )
    # find the first velocity bin where Ri is within the threshold
    # will be a function of temperature because of broadscasting
    u_crit = (
        u_mid.where(in_threshold)
        .min(dim=Bins.U)
        .fillna(u_mid.max())
        .assign_coords({dn.T: (Bins.T, [iv.mid for iv in ds[Bins.T].values])})
    )
    return u_crit

    # embed(globals(), locals(), vi_mode=True)


def find_many_u_crit(
    case_names: list[str], graphs: list[FlowGraph], U: xr.DataArray, T: xr.DataArray
):
    # TODO: take cfg and calc here, and save
    rp = prep_Ri_calc(U, T)
    u_crits = [find_plan_u_crit(calc_plan_Ri(g, rp)) for g in graphs]
    da = xr.concat(u_crits, dim=dn.case_name).assign_coords({dn.case_name: case_names})
    embed(globals(), locals(), vi_mode=True)

    return da


def filter_pressure_regime():
    pass
