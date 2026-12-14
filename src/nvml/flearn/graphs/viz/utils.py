from typing import NamedTuple

import iplotx as ipx
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from plyze.flow_graph.interfaces import FlowGraph

matplotlib.use("module://matplotlib-backend-kitty")


# TODO: rename util


class GraphStyle(NamedTuple):
    zone_color: str
    edge_color: float = 0.7
    external_node_color: float = 0.7
    size: int = 18

    def get_style(self, node_colors: dict):
        return {
            "vertex": {"facecolor": node_colors, "size": self.size},
            "edge": {"color": self.edge_color},
        }


def wrap_subplots(num_plots: int, max_cols: int = 4):
    def division_with_remainder(a: int, b: int):
        q = a // b
        r = a % b
        return q, r

    n_rows, remainder = division_with_remainder(num_plots, max_cols)

    fig, axes = plt.subplots(nrows=n_rows + 1, ncols=max_cols)
    return fig, axes.flatten()


def plot_one(
    G: FlowGraph,
    ax: Axes,
    style: GraphStyle,
    label: str = "",
):

    node_colors = {
        n: style.external_node_color if n in G.external_node_names else style.zone_color
        for n in G.nodes
    }
    full_style = style.get_style(node_colors)
    ipx.plot(G, ax=ax, layout=G.layout, style=full_style)
    ax.set_title(label)
    return ax


def plot_many_graphs(
    graphs: list[FlowGraph], labels: list[str], style=GraphStyle("blue")
):
    fig, axes = wrap_subplots(len(graphs))
    for ax, g, lab in zip(axes.flat, graphs, labels):
        plot_one(g, ax, style, lab)

    return fig
