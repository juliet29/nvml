from cyclopts import App

from nvml.flearn.graphs.area_dist import (
    NormalizedAreasDatasetMaker,
    add_labels_to_case_df,
)
from nvml.flearn.graphs.make_grk import ManyLabelsGklDatasetMaker
from nvml.flearn.kernel.make_kernel import save_kernels
from nvml.flearn.pca.make_pca import save_pcas
from p2._active_study import active_study as acy

fgraph_app = App(
    name="fgraph",
    help="Graph features data and figure generation",
)


@fgraph_app.command()
def make_norm_areas(
    true_run: bool = False,
    save: bool = False,
    njobs: int = 16,
):
    rd = NormalizedAreasDatasetMaker(
        acy.graph_cfg,
        acy.graph_feat_paths.normalized_areas,
        true_run=true_run,
        save=save,
        njobs=njobs,
    )
    rd.run()


@fgraph_app.command()
def make_labeled_norm_areas():
    base = acy.graph_feat_paths
    add_labels_to_case_df(base.normalized_areas, base.normalized_area_labels)


@fgraph_app.command()
def make_graphs(
    true_run: bool = False,
    save: bool = False,
    njobs: int = 28,
):
    rd = ManyLabelsGklDatasetMaker(
        acy.graph_cfg,
        acy.graph_feat_paths.gk_graphs_joblib(test=not true_run),
        acy.graph_feat_paths.normalized_area_labels,
        case_path=acy.graph_feat_paths.case_names,
        true_run=true_run,
        save=save,
        njobs=njobs,
    )
    rd.run()


@fgraph_app.command()
def make_kernels(true_run: bool = False):
    base = acy.graph_feat_paths
    save_kernels(
        base.gk_graphs_joblib(not true_run), base.kernel_matrices_h5(not true_run)
    )


@fgraph_app.command()
def make_pcas():
    base = acy.graph_feat_paths
    save_pcas(base.kernel_matrices_h5(test=False), base.pca_h5)


# @fgraph_app.command()
# def prev_norm_areas():
#
#     # ruff: disable[F401, E402]
#     import matplotlib
#     import matplotlib.pyplot as plt
#     import polars as pl
#     import seaborn as sns
#     from ptpython.repl import embed
#
#     matplotlib.use("module://matplotlib-backend-kitty")
#
#     path = acy.graph_feat.normalized_areas
#     df = pl.read_parquet(path)
#
#     embed(globals(), locals(), vi_mode=True)
