import xarray as xr
from plyze.flow_graph.interfaces import Edge, FlowGraph, ZoneNode

from nvml import das, dn


def calc_qdim_edge(edge: Edge, graph: FlowGraph, U: xr.DataArray):
    ed = edge.data
    f_in = ed.flow_in.sel({dn.datetime: U[dn.datetime]}) / (ed.surface_area * U)
    f_in.name = dn.q_dim
    return f_in


def calc_plan_qdim(
    graph: FlowGraph, U: xr.DataArray, wind_speed_cutoff: float = das.wind_speed_cutoff
):
    U_1 = U.where(cond=U >= wind_speed_cutoff, drop=True)

    flows = [calc_qdim_edge(edge, graph, U_1) for edge in graph.edges_with_data]
    is_ext = [1 if i.is_external else 0 for i in graph.edges_with_data]
    edge_nums = list(range(len(flows)))
    da = xr.concat(flows, dim=dn.edge_num).assign_coords(
        {dn.edge_num: edge_nums, dn.is_external: (dn.edge_num, is_ext)}
    )

    return da


def calc_zone_inflow_across_plan(
    G: FlowGraph, U: xr.DataArray, wind_speed_cutoff: float = das.wind_speed_cutoff
):
    def calc(zone: ZoneNode):
        # get all edges
        edge_names = G.get_edges_of_zone(zone)
        edges = [
            i
            for i in G.edges_with_data
            if i.as_tuple in edge_names or i.as_tuple_reverse in edge_names
        ]
        if not edges:
            return None
        edge_qdims = [calc_qdim_edge(i, G, U_1) for i in edges]
        edge_nums = list(range(len(edge_qdims)))

        qdim_da = xr.concat(edge_qdims, dim=dn.edge_num).assign_coords(
            {dn.edge_num: edge_nums}
        )

        net_inflow_per_area = qdim_da.sum(dim=dn.edge_num) / zone.data.area
        return net_inflow_per_area

    U_1 = U.where(cond=U >= wind_speed_cutoff, drop=True)
    inflows = [i for i in (calc(z) for z in G.zone_nodes) if i is not None]
    zone_ix = list(range(len(inflows)))
    plan_da = xr.concat(inflows, dim=dn.space_ix).assign_coords({dn.space_ix: zone_ix})
    return plan_da
