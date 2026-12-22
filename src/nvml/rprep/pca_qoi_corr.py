from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger
from nvml.rprep.fgraph.component_corr import CorrNames as cn
from ptpython.repl import embed  # noqa
from scipy.stats import bootstrap
from tqdm import tqdm
from utils4plans.io import make_dir

from nvml import dn
from nvml.constants import QOINames
from nvml.flearn.interfaces import KernelId, PCAData
from nvml.qoi.make_flow_data import QOIData
from nvml.rprep.reg_sources import RegData
from nvml.xr_helpers import WindDirectionBinNames


# here because also reads qois.. but may move to flearn
# interpretabilit would live just in flearn/kernel
#
class CorrNames:
    pt_est = "pt_est"
    low = "low"
    high = "high"
    sign = "sign"


cn = CorrNames


def assess_and_save_correlated_components(
    qoi: QOINames,
    pca_path: Path,
    qoi_path: Path,
    cases_path: Path,
    out_path: Path,
    kernel_id: KernelId,
    wind_drn: WindDirectionBinNames,
    var_exp_perc: int,
    random_state: int,
    _n_resamples: int = 1000,  # TODO: put in das
    test: bool = True,
):
    # find components that explain x perc of variance later, for now just take 70
    n_resamples = 50 if test else _n_resamples

    pcad = PCAData.load(pca_path, kernel_id)
    N = min(5 if test else 70, pcad.n_components)  # put this into a das..
    qd = QOIData.load(qoi_path, wind_drn)
    rdf = RegData(
        qoi=qd.as_dataframe(), pcas=pcad.as_dataframe(cases_path, N)
    ).joined_on_case()

    y = rdf.select(qoi).to_series().to_numpy()

    def get_corr(x, y):
        corr = np.corrcoef(x, np.log(y))[
            0, 1
        ]  # retuns 2 by 2 matrix  # taking log because qoi is non-gaussian
        return corr

    def calc(ix):
        name = pcad.cname(ix)
        x = rdf.select(name).to_series().to_numpy()

        ci = bootstrap(
            (x, y),
            get_corr,
            n_resamples=n_resamples,
            paired=True,
            vectorized=False,
            rng=random_state,
        ).confidence_interval

        d = {
            dn.components: name,
            cn.pt_est: get_corr(x, y),
            cn.low: ci.low,
            cn.high: ci.high,
        }

        if test:
            logger.debug(f"pc_{ix}: {d}")
        return d

    res = [calc(ix) for ix in tqdm(range(N))]
    df = pl.DataFrame(res)
    make_dir(out_path)
    df.write_parquet(out_path)

    logger.success(f"Saved to {out_path}")

    return df


# TODO: join together
def filter_pcs(path: Path):
    df = (
        (
            # remove components that are not significant -> CIs cross zero boundary
            pl.read_parquet(path)
            .with_columns(
                (pl.col(cn.low).sign() == pl.col(cn.high).sign()).alias(cn.sign)
            )
            .filter(pl.col(cn.sign))
        )
        .sort(by=pl.col(cn.pt_est).abs(), descending=True)
        ## get component as int -> TODO: re-run and fix this
        .with_columns(pl.col(dn.components).str.extract(r"(\d+)$").cast(pl.Int64))
    )
    return df
