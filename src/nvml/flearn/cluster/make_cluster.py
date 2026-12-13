from itertools import product
from pathlib import Path
from typing import get_args

from loguru import logger
from numpy.typing import NDArray
from sklearn.cluster import SpectralClustering
from sklearn.metrics import silhouette_samples

from nvml import das
from nvml.flearn.graphs.labels import LabelSchemeNames
from nvml.flearn.interfaces import (
    ClusterData,
    ClusterId,
    KernelData,
    KernelNames,
    save_group_datasets,
)


def cluster(X: NDArray, k: int, random_state: int = das.random_state):
    model = SpectralClustering(
        n_clusters=k,
        affinity="precomputed",
        random_state=random_state,
        assign_labels="cluster_qr",  # More deterministic labels
    )
    labels: NDArray = model.fit_predict(X)
    return model, labels


def make_cluster_data_with_silhouette_scores(X: NDArray, k: int):
    _, labels = cluster(X, k)
    coeffs: NDArray = silhouette_samples(X, labels)  # pyright: ignore[reportAssignmentType]
    return labels, coeffs


def save_clusters(
    kernel_path: Path, out_path: Path, n_clusters: list[int] = das.n_clusters
):

    def make(kernel, scheme, k):
        id = ClusterId(kernel, scheme, k)
        logger.info(f"Saving cluster for {id.get_name()}")

        matrix = KernelData.load(kernel_path, id).matrix

        labels, coeffs = make_cluster_data_with_silhouette_scores(matrix, k)
        return ClusterData(id, labels, coeffs)

    groups = list(
        product(get_args(KernelNames), get_args(LabelSchemeNames), n_clusters)
    )
    data = (make(*g) for g in groups)
    save_group_datasets(out_path, data)
