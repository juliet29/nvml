from itertools import product
from pathlib import Path
from typing import get_args

import joblib
from loguru import logger

from nvml.flearn.graphs.labels import LabelSchemeNames
from nvml.flearn.graphs.make_grk import GKDict
from nvml.flearn.interfaces import (
    KernelData,
    KernelId,
    KernelNames,
    save_group_datasets,
)
from nvml.flearn.kernel.interfaces import kernel_fxs


def make_kernel_matrix(gk_dict: GKDict, scheme: LabelSchemeNames, kernel: KernelNames):
    fx = kernel_fxs[kernel]()

    # shortest path handling for expensive subgraph matching..
    if kernel == "sm" and scheme == "null":
        graphs = gk_dict[scheme][0:50]

    elif kernel == "sm":
        graphs = gk_dict[scheme][0:100]
    else:
        graphs = gk_dict[scheme]

    matrix = fx.fit_transform(graphs)
    return matrix


def save_kernels(gk_graph_path: Path, out_path: Path):

    gk_dict: GKDict = joblib.load(gk_graph_path)

    def make(kernel, scheme):
        id = KernelId(kernel, scheme)
        logger.info(f"Creating matrix for {id.get_name()}")
        matrix = make_kernel_matrix(gk_dict, scheme, kernel)
        return KernelData(id, matrix)

    groups = list(product(get_args(KernelNames), get_args(LabelSchemeNames)))
    data = (make(*g) for g in groups)
    save_group_datasets(out_path, data)
