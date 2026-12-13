from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from cyclopts import App
from nvml._study.config.cstore import CONFIGS_DICT
from nvml.flearn.cluster.interfaces import ClusterData
from nvml.settings import settings
from utils4plots import save_mpl_fig
from utils4plots.colors import DefaultColors

from nvml import DataPaths as dp
from nvml.flearn.cluster.viz_sil import score_plot, study_sil_score
from nvml.flearn.pca.make_pca import KernelId
from nvml.flearn.pca.viz_scree import plot_scree
from nvml.io import read_graph

fig_learned = App("learned")

_colors = DefaultColors()
CLUSTER_COLORS = [c for c in _colors.lst() if c != _colors.dim_grey]
EXTERNAL_COLOR = _colors.dim_grey


@fig_learned.command()
def scree(
    kernel: str = "wl",
    label: str = "int_ext",
    out: Path = settings.fig_path("pca", "scree"),
):
    fig = plot_scree(dp.kern.v2.pca_h5, KernelId(kernel, label))
    save_mpl_fig(fig, out)


@fig_learned.command()
def cluster_graphs(kernel: str = "wl", label_scheme: str = "int_ext"):
    cfg = CONFIGS_DICT["msd_aug20"]
    n_examples = 3

    for k in [2, 3, 4]:
        cd = ClusterData(dp.kern.v2.clusters_h5, kernel, label_scheme, k)
        fig, axes = plt.subplots(k, n_examples, figsize=(3.5 * n_examples, 3 * k))
        axes = np.atleast_2d(axes)

        def draw(ax, ix: int, color):
            graph = read_graph(cfg.get_one_graph_path(ix))
            node_colors = [
                EXTERNAL_COLOR if n in graph.external_node_names else color
                for n in graph.nodes
            ]
            nx.draw(
                graph,
                pos=graph.layout,
                ax=ax,
                node_color=node_colors,
                node_size=120,
                edge_color="0.6",
                with_labels=False,
            )
            ax.set_title(f"{cfg.get_one_case(ix)} ({cd.coeffs[ix]:.2f})", fontsize=8)

        for cluster in range(k):
            color = CLUSTER_COLORS[cluster % len(CLUSTER_COLORS)]
            members = np.flatnonzero(cd.labels == cluster)
            reps = members[np.argsort(cd.coeffs[members])[::-1]][:n_examples]
            for col in range(n_examples):
                if col < len(reps):
                    draw(axes[cluster][col], int(reps[col]), color)
                else:
                    axes[cluster][col].axis("off")
            axes[cluster][0].text(
                -0.12,
                0.5,
                f"Cluster {cluster}",
                rotation=90,
                va="center",
                ha="center",
                fontsize=10,
                color=color,
                fontweight="bold",
                transform=axes[cluster][0].transAxes,
            )

        save_mpl_fig(fig, settings.fig_path("cluster", f"example_graphs_k{k}"))


@fig_learned.command()
def silhouette(
    kernel: str = "wl",
    label: str = "int_ext",
    out: Path = settings.fig_path("cluster", "silhouette"),
):
    with h5py.File(dp.kern.v2.kernel_matrices_h5, "r") as f:
        X = np.array(f[f"{kernel}/{label}"])
    scores = study_sil_score(X, [2, 3, 4, 5])
    fig, ax = plt.subplots()
    score_plot(scores, ax)
    save_mpl_fig(fig, out)
