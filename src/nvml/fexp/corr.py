from collections import defaultdict

import numpy as np
import polars as pl
import polars.selectors as cs
from loguru import logger
from ptpython.repl import embed  # noqa
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from nvml import dfc
from nvml.fexp.data.interfaces import (
    ExplicitFeatureDataPaths,
    ExplicitFeaturesData,
    FexpSource,
)
from nvml.xr_helpers import WindDirectionBinNames


def show_feature_corr(paths: ExplicitFeatureDataPaths, wind_drn: WindDirectionBinNames):
    df = ExplicitFeaturesData.load(paths, wind_drn).df
    cols = df.columns
    corr = df.corr()

    # Mask upper triangle: keep row_idx > col_idx (or >= if keep_diag=True)
    op = lambda r, c: r >= c  # if keep_diag else (lambda r, c: r > c)

    masked = corr.with_row_index("r").select(
        pl.Series("col", cols),
        *[
            pl.when(op(pl.col("r"), i))
            .then(pl.col(c))
            .otherwise(float("nan"))  # or None to display 'null'
            .alias(c.replace("_", "\n"))
            for i, c in enumerate(cols)
        ],
    )

    with pl.Config(
        tbl_cols=-1,
        tbl_rows=-1,
        float_precision=2,
        tbl_width_chars=160,
        tbl_hide_dataframe_shape=True,
        tbl_hide_column_data_types=True,
    ):
        print(masked)


def find_uncorr_blocks(
    source: FexpSource,
    tau: float,  # max allowed correlation TODO: should be in active_settings / das
    pinned: list[str] = [dfc.ww],
    show: bool = False,
):
    df = source.frame()
    other_cols = [c for c in df.columns if c not in pinned]
    logger.info(f"Calculationg correlations for {other_cols}")
    corr_df = (
        df.select(other_cols)
        .with_columns(cs.boolean().cast(pl.Int32))
        .drop(~cs.numeric())
        .corr()
    )
    logger.info("Done calculating correlations")

    dist_matrix = 1 - np.abs(corr_df.to_numpy())
    np.fill_diagonal(dist_matrix, 0)

    # Single linkage = connected components at |r| >= tau
    Z = linkage(squareform(dist_matrix, checks=False), method="average")
    labels = fcluster(Z, t=1 - tau, criterion="distance")

    blocks_dict = defaultdict(list)
    for feat, block in zip(corr_df.columns, labels):
        blocks_dict[int(block)].append(feat)

    blocks_dict = dict(blocks_dict)

    next_id = max(blocks_dict) + 1
    for i, feat in enumerate(pinned):
        blocks_dict[next_id + i] = [feat]

    # blocks_df = (
    #     pl.DataFrame({"feature": corr_df.columns, "block": labels})
    #     .group_by("block")
    #     .agg(pl.col("feature"))
    #     .sort("block")
    # )
    #
    if show:
        from pprint import pprint

        pprint(blocks_dict)

    return blocks_dict
