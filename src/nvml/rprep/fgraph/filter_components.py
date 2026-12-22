from pathlib import Path

import polars as pl

from nvml import dn
from nvml.rprep.fgraph.component_corr import CorrNames as cn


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
