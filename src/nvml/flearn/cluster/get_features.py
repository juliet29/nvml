import numpy as np

from nvml.flearn.cluster.interfaces import ClusterData


def create_features(cd: ClusterData):
    labels = cd.labels
    coeffs = cd.coeffs
    return np.where(coeffs <= 0, -1, labels).astype(int)
