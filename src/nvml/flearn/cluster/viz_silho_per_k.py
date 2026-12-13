from pathlib import Path

import matplotlib.pyplot as plt

from nvml import das
from nvml.flearn.interfaces import ClusterData, ClusterId, KernelId


def sil_score(cd: ClusterData):
    return float(cd.coeffs.mean())


def plot_silho_per_k(
    cluster_path: Path, kernel_id: KernelId, n_clusters: list[int] = das.n_clusters
):
    def score(k):
        cid = ClusterId(kernel_id.kernel, kernel_id.scheme, k)
        cd = ClusterData.load(cluster_path, cid)
        return sil_score(cd)

    scores = [score(i) for i in n_clusters]

    fig, ax = plt.subplots()
    ax.plot(n_clusters, scores, marker="o")
    ax.set(xlabel="k", ylabel="Silhouette score")

    return fig, kernel_id.path_name
