import xarray as xr
from plyze.flow_graph.interfaces import Edge, FlowGraph, ZoneNodeData

from nvml import dn


def calc_Tdiff_edge(edge: Edge, graph: FlowGraph, T: xr.DataArray):
    def get_temp(name):
        data = graph.get_node_data(name)
        assert isinstance(data, ZoneNodeData)
        return data.temperature.drop_vars(dn.space_name)

    if edge.is_external:
        T_i = get_temp(edge.internal_node)
    else:
        ti, tj = get_temp(edge.u), get_temp(edge.v)
        T_i = (ti + tj) / 2

    # match datetimes in case T is changed for any reason
    dT = T_i.sel({dn.datetime: T[dn.datetime]}) - T
    dT.name = dn.dT
    return dT


def calc_Tdiff_plan(graph: FlowGraph, T: xr.DataArray):
    # TODO: may need to filter according to how have filtered U.., but may keep it in the graph
    temps = [calc_Tdiff_edge(edge, graph, T) for edge in graph.edges_with_data]
    edge_nums = list(range(len(temps)))
    da = xr.concat(temps, dim=dn.edge_num).assign_coords({dn.edge_num: edge_nums})
    return da
