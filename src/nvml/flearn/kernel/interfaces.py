from functools import partial
from typing import Callable

import numpy as np
from grakel import Graph as grk_graph
from grakel import (  # noqa
    GraphletSampling,
    Kernel,
    ShortestPath,
    SubgraphMatching,
    VertexHistogram,
    WeisfeilerLehman,
)

from nvml.flearn.interfaces import KernelNames

KFxType = Callable[[list[grk_graph]], np.ndarray]


def mkf(grk_class: type[Kernel], **kwargs):
    return grk_class(normalize=True, **kwargs)


kernel_fxs: dict[KernelNames, Callable[[], Kernel]] = {
    "wl": partial(mkf, WeisfeilerLehman),
    # "sp": partial(mkf, ShortestPath),
    "sm": partial(mkf, SubgraphMatching, k=4, n_jobs=28, verbose=True),
}
