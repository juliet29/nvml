from itertools import product
from pathlib import Path
from typing import get_args

from loguru import logger
from numpy.typing import NDArray
from sklearn.decomposition import KernelPCA

from nvml.flearn.interfaces import (
    KernelData,
    KernelId,
    KernelNames,
    LabelSchemeNames,
    PCAData,
    save_group_datasets,
)


def compute_pca(X: NDArray):
    model = KernelPCA(kernel="precomputed")
    components = model.fit_transform(X)
    eigenvalues = model.eigenvalues_
    return components, eigenvalues


def save_pcas(kernel_path: Path, out_path: Path):

    def make(kernel, scheme):
        id = KernelId(kernel, scheme)
        logger.info(f"Saving PCA for {id.get_name()}")

        # find the relevant kernel
        matrix = KernelData.load(kernel_path, id).matrix

        components, eigenvalues = compute_pca(matrix)
        return PCAData(id, components, eigenvalues)

    logger.info(f"Saved to {out_path}")
    groups = list(product(get_args(KernelNames), get_args(LabelSchemeNames)))
    data = (make(*g) for g in groups)
    save_group_datasets(out_path, data)
    logger.success(f"Saved to {out_path}")
