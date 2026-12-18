from typing import Callable, Concatenate, ParamSpec

import xarray as xr
from plyze.flow_graph.interfaces import Edge, FlowGraph

from nvml import das, dn
from nvml.qoi.calcs.flow import calc_qdim_edge
from nvml.qoi.calcs.temperature import calc_Tdiff_edge
from nvml.utils import Physics

P = ParamSpec("P")


RHO = 1.225  # kg/m3  # TODO: verify from energyplus
G = 9.8  # TODO..


def calc_Ri_across_edges(graph: FlowGraph, ds: xr.Dataset, T: xr.DataArray):
    def get_height_factor(edge: Edge):
        height = das.window_height if edge.is_external else das.door_height
        return (
            Physics.g * Physics.rho * height
        )  # TODO: not totally accurate -> need more data in plyze

    edge_data = xr.DataArray(
        [get_height_factor(e) for e in graph.edges_with_data],
        dims=dn.edge_num,
        coords={dn.edge_num: list(range(graph.number_of_edges()))},
    )
    temporal_edge_data = edge_data / T
    Ri = ds[dn.dT] / (ds[dn.q_dim] ** 2) * temporal_edge_data
    Ri.name = dn.Ri
    return Ri


# TODO: move to utils, replace qdim_plan
def calc_across_edges(
    f: Callable[Concatenate[Edge, FlowGraph, P], xr.DataArray],
    graph: FlowGraph,
    *args: P.args,
    **kwargs: P.kwargs,
):
    # returns a time series
    #
    res = [f(edge, graph, *args, **kwargs) for edge in graph.edges_with_data]
    edge_nums = list(range(len(res)))
    da = xr.concat(res, dim=dn.edge_num).assign_coords({dn.edge_num: edge_nums})
    da.name = res[0].name
    return da  # dt by n_edges


def assemble_buoyancy_data_across_plan(
    T: xr.DataArray, U: xr.DataArray, graph: FlowGraph
):
    qdim = calc_across_edges(calc_qdim_edge, graph, U=U)
    dT = calc_across_edges(calc_Tdiff_edge, graph=graph, T=T)
    ds = xr.Dataset({i.name: i for i in [qdim, dT]})
    Ri = calc_Ri_across_edges(graph, ds, T)

    is_ext = [1 if i.is_external else 0 for i in graph.edges_with_data]

    full_ds = ds.assign({Ri.name: Ri}).assign_coords(
        {dn.is_external: (dn.edge_num, is_ext), dn.U: (dn.datetime, U.data)}
    )
    return full_ds
