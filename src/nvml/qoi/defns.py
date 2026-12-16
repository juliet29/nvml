import xarray as xr
from plyze.flow_graph.interfaces import FlowGraph

from nvml import dn
from nvml.constants import QOINames
from nvml.qoi.calcs.flow import calc_plan_qdim, calc_zone_inflow_across_plan


def calc_intake(da: xr.DataArray):
    da1 = da.sel({dn.is_external: 1}).sum(dim=dn.edge_num)
    return da1


def calc_interzonal_ratio(da: xr.DataArray):
    intake = calc_intake(da)
    internal = da.sel({dn.is_external: 0}).sum(dim=dn.edge_num)
    return internal / (intake + internal)


def calc_uniformity_index(G: FlowGraph, U: xr.DataArray):
    da = calc_zone_inflow_across_plan(G, U)

    p75 = da.quantile(0.75, dim=dn.space_ix)
    p25 = da.quantile(0.25, dim=dn.space_ix)
    variation = (p75 - p25) / (p75 + p25)
    uniformity = 1 - variation
    return uniformity


def calc_flow_qois(
    graph: FlowGraph,
    ambient_ds: xr.Dataset,
):
    U = ambient_ds[dn.wind_speed]
    da = calc_plan_qdim(graph, U)

    # TODO: add type guard so this stays consistent
    vals: dict[QOINames, xr.DataArray] = {
        dn.intake: calc_intake(da),
        dn.izr: calc_interzonal_ratio(da),
        dn.ui: calc_uniformity_index(graph, U),
    }
    return xr.Dataset(
        vals
    )  # NEED TO CHECK ALL PLACES THIS IS CALLED FOR DN REF.. OR JUST BREAK


# we only get dfc AFTER hAVE collated
