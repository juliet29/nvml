from pathlib import Path

import polars as pl

from nvml.rprep.fgraph.component_corr import CorrNames as cn


def filter_pcs(path: Path):
    df = (
        pl.read_parquet(path)
        .with_columns((pl.col(cn.low).sign() == pl.col(cn.high).sign()).alias(cn.sign))
        .filter(pl.col(cn.sign))
    ).sort(by=pl.col(cn.pt_est).abs(), descending=True)
    return df
