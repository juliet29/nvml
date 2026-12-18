from typing import NamedTuple

import networkx as nx
import numpy as np
from plyze.flow_graph.interfaces import FlowGraph
from plyze.metrics.calculators import PlanMetricsCalculator
from plyze.metrics.interfaces import MetricHolder
from plyze.metrics.registries import PlanMetricRegistry as pmr


class BulkPlan(NamedTuple):
    area: float
    num_rooms: int


# class BulkPlan:
#     area = "area"
#     num_rooms = "num_rooms"
#


class GraphTheory(NamedTuple):
    avg_edges_per_node: float
    max_degree: float
    node_connectivity: float
    fraction_connected_nodes: float
    n_components: int


# TODO: may be better to have these be constant dicts with strings so can collect names.


def calc_plan_area_metrics(G: FlowGraph):
    holder = MetricHolder()
    PlanMetricsCalculator(G, holder)()
    d = holder.holder_dict
    return BulkPlan(d[pmr.area.name], d[pmr.num_rooms.name])  # pyright: ignore[reportArgumentType]


def calc_graph_theory_metrics(G: FlowGraph):
    epn = len(G.edges) / len(G.nodes)

    # max degree
    dg = np.array([G.degree(i) for i in G.nodes])
    max_deg = np.max(dg)

    # many graphs have at least one isolated node..
    largest_cc = max(nx.connected_components(G), key=len)
    node_connectivity = nx.node_connectivity(G.subgraph(largest_cc))

    # fraction of nodes in largest connected component
    lcc_fraction = len(largest_cc) / len(G.nodes)
    n_components = nx.number_connected_components(G)

    return GraphTheory(epn, max_deg, node_connectivity, lcc_fraction, n_components)
