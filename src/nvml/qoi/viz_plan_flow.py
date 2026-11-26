import numpy as np
import xarray as xr
from plyze.flow_graph.interfaces import FlowGraph


def edge_median_net_flow(edge, wind_mask) -> float:
    net = (edge.data.flow_in - edge.data.flow_out).to_numpy()
    values = net[wind_mask]
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else float("nan")


def plan_edge_flows(graph: FlowGraph, wind_mask) -> dict:
    return {
        edge.as_tuple: edge_median_net_flow(edge, wind_mask)
        for edge in graph.edges_with_data
    }


def subsurface_flow_dataarray(graph: FlowGraph, subsurfaces, wind_mask) -> xr.DataArray:
    by_pair = {
        frozenset(pair): flow
        for pair, flow in plan_edge_flows(graph, wind_mask).items()
    }
    names, values = [], []
    for subsurface in subsurfaces:
        pair = frozenset({subsurface.edge.space_a, subsurface.edge.space_b})
        flow = by_pair.get(pair)
        if flow is not None and np.isfinite(flow):
            names.append(subsurface.subsurface_name.upper())
            values.append(flow)
    return xr.DataArray(values, coords={"space_names": names}, dims="space_names")
