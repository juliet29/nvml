from pathlib import Path

import numpy as np
from loguru import logger
from ptpython.repl import embed  # noqa
from scipy.stats import bootstrap

from nvml import das
from nvml.constants import QOINames
from nvml.flearn.interfaces import KernelId, PCAData
from nvml.qoi.make_flow_data import QOIData
from nvml.xr_helpers import WindDirectionBinNames

# here because also reads qois.. but may move to flearn
# interpretabilit would live just in flearn/kernel


def assess_correlated_components(
    qoi: QOINames,
    pca_path: Path,
    qoi_path: Path,
    kernel_id: KernelId,
    _n_resamples: int = 100,  # TODO: put in das
    wind_drn: WindDirectionBinNames = das.wind_drn,
    var_exp_perc: int = das.percentage_of_variance_explained,
    random_state: int = das.random_state,
    test: bool = True,
):
    # find components that explain x perc of variance later, for now just take 70
    N = 5 if test else 70
    n_resamples = 20 if test else _n_resamples

    pcad = PCAData.load(pca_path, kernel_id)
    comps = pcad.components[:, :N]
    qd = QOIData.load(qoi_path, wind_drn)

    y = qd.dataset[qoi].data

    # embed(globals(), locals(), vi_mode=True)
    # assert (
    #     comps.shape[0] == y.shape
    # )  # TODO: this will fail here.. need to save list of passing graphs when make grakel and use this to index y. or the recerse.. compute a minimal manifest..

    def get_corr(x, y):
        corr = np.corrcoef(x, np.log(y))[
            0, 1
        ]  # retuns 2 by 2 matrix  # taking log because non-gaussian
        return corr

        pass

    pass
    output = np.empty(shape=(N, 2))
    for ix in range(N):
        # logger.debug(f"Starting bootstrap for pc {ix}")
        x = comps[: y.shape[0], ix]  # TEMP because of fails
        # data = np.column_stack([x, y])
        res = bootstrap(
            (x, y),
            get_corr,
            n_resamples=n_resamples,
            paired=True,
            vectorized=False,
            rng=random_state,
        )
        output[ix] = np.array([*res.confidence_interval])
        logger.debug(
            f"pc_{ix}: {res.confidence_interval.low:.3f}, {res.confidence_interval.high:.3f}"
        )

    logger.debug(output)

    return output
