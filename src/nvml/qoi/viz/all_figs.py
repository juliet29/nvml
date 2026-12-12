from enum import StrEnum
from functools import cache
from pathlib import Path

from nvml.qoi.viz.viz_amb import (
    plot_ambient_dep_scatter_per_qoi,
    plot_qoi_ambient_corr_dist,
)


class QOIFigs(StrEnum):
    amb_scatter = "amb_scatter"
    amb_distrib_of_corr = "amb_distrib_of_corr"


def save_figure() -> Path:
    pass


def join_parts() -> Path:
    pass


def save_multi_fig(fig_name, figs, labels):
    for f, lab in zip(figs, labels):
        full_path = join_parts(fig_name, lab)
        save_figure(f, full_path)


def generate_figures(folder_path: Path, only: set[QOIFigs] = frozenset()):

    @cache
    def data():
        return 0, 1
        pass

    def amb_dist():
        fig_name = QOIFigs.amb_distrib_of_corr

        qoi, ambient_data = data()
        qois = []
        amb_vars = []
        figs, labels = plot_qoi_ambient_corr_dist(qoi, ambient_ds, qois, amb_vars)
        save_multi_fig(fig_name, figs, labels)

    def amb_scatter():
        # TODO: add golder path here..
        fig_name = QOIFigs.amb_distrib_of_corr

        qoi, ambient_data = data()
        qois = []
        amb_vars = []
        q = ""
        figs, labels = plot_ambient_dep_scatter_per_qoi(q, qoi, ambient_ds)
        save_multi_fig(fig_name, figs, labels)

    build = {QOIFigs.amb_distrib_of_corr: amb_dist, QOIFigs.amb_scatter: amb_scatter}
    chosen = only or build.keys()
    return {fig: build[fig]() for fig in chosen}
