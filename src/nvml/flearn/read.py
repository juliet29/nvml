from pathlib import Path

import polars as pl

from nvml import dfc
from nvml.flearn.cluster.get_features import create_features
from nvml.flearn.interfaces import ClusterData, ClusterId, KernelId, PCAData


def prepare_pca_df(pca_path: Path, kernel_id: KernelId, n: int):
    pcd = PCAData.load(pca_path, kernel_id)
    pca = pcd.components[:, :n]
    pcns = [f"pc_{i}" for i in range(n)]
    return pl.DataFrame(pca, schema=pcns)


def prepare_cluster_df(cluster_path: Path, cid: ClusterId):
    cd = ClusterData.load(cluster_path, cid)
    feature = create_features(cd)
    return pl.DataFrame({dfc.cluster: feature})
