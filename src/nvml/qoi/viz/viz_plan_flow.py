import numpy as np
import xarray as xr
from plyze.flow_graph.interfaces import FlowGraph

from nvml import dn

SECTOR_CENTER = {"N": 0.0, "E": 90.0, "S": 180.0, "W": 270.0}


def representative_snapshot_index(ambient_ds: xr.Dataset, wind_drn: str) -> int:
    wind_drn_values = ambient_ds[dn.wind_drn].to_numpy()
    wind_speed = ambient_ds[dn.wind_speed].to_numpy()

    angle_dist = np.abs((wind_drn_values - SECTOR_CENTER[wind_drn] + 180) % 360 - 180)
    in_sector = angle_dist <= 22.5
    speed_dist = np.abs(wind_speed - np.median(wind_speed[in_sector]))

    score = np.where(in_sector, speed_dist, np.inf)
    return int(np.argmin(score))


def edge_net_flow_at(edge, snapshot_ix: int) -> float:
    net = (edge.data.flow_out - edge.data.flow_in).to_numpy()
    value = net[snapshot_ix]
    return float(value) if np.isfinite(value) else float("nan")


def plan_edge_flows(graph: FlowGraph, snapshot_ix: int) -> dict:
    return {
        edge.as_tuple: edge_net_flow_at(edge, snapshot_ix)
        for edge in graph.edges_with_data
    }


def subsurface_flow_dataarray(graph: FlowGraph, subsurfaces, snapshot_ix) -> xr.DataArray:
    by_pair = {
        frozenset(pair): flow
        for pair, flow in plan_edge_flows(graph, snapshot_ix).items()
    }
    names, values = [], []
    for subsurface in subsurfaces:
        pair = frozenset({subsurface.edge.space_a, subsurface.edge.space_b})
        flow = by_pair.get(pair)
        if flow is not None and np.isfinite(flow):
            names.append(subsurface.subsurface_name.upper())
            values.append(flow)
    return xr.DataArray(values, coords={"space_names": names}, dims="space_names")
