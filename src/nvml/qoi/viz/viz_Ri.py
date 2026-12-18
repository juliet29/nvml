import xarray as xr
from plyze.flow_graph.interfaces import FlowGraph

from nvml import dn
from nvml.qoi.qoi_assess.Ri_edge import assemble_buoyancy_data_across_plan


def plot_q_vs_Ri(graph: FlowGraph, ads: xr.Dataset):
    # downselect time
    tads = ads.sel({dn.datetime: ads[dn.datetime].dt.month == 7})
    ds = assemble_buoyancy_data_across_plan(tads[dn.t_out], tads[dn.wind_speed], graph)
    # TODO: calculate binned Us.., and make U the index
    ds.plot.scatter(x=dn.q_dim, y=dn.Ri, hue=dn.is_external)
    pass

    pass
