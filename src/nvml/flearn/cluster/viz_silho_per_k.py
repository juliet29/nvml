from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from nvml.settings import settings
from utils4plots import save_mpl_fig

from nvml import DataPaths as dp
from nvml.flearn.cluster.viz_sil import score_plot, study_sil_score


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
