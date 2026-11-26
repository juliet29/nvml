from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from numpy.typing import NDArray

from nvml.flearn.pca.make_pca import PCAData, PCAId


def get_pca_data(pca_path: Path, pca_id: PCAId):
    pca_file = h5py.File(pca_path, "r")
    d = pca_file[pca_id.name]
    assert isinstance(d, h5py.Group)
    pcd = PCAData(d)
    return pcd


def calc_var_ratio(eigenvalues: NDArray):
    evr = eigenvalues / np.sum(eigenvalues)
    evrs = np.sort(evr)[::-1]
    cs = np.cumsum(evrs)
    return evrs, cs


def plot_scree(pca_path: Path, pca_id: PCAId):
    data = get_pca_data(pca_path, pca_id)

    logger.info(f"Plotting for {pca_id.name}")
    fig, ax = plt.subplots()

    evrs, cs = calc_var_ratio(data.eigenvalues)
    x = np.arange(1, len(evrs) + 1)

    ax.bar(x, evrs, alpha=0.4, label="explained variance ratio")
    ax.plot(x, cs, color="crimson", marker=".", ms=4, label="cumulative")
    ax.set(xlabel="component", ylabel="variance ratio")
    ax.legend()

    return fig
