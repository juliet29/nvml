from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("module://matplotlib-backend-kitty")

import polars as pl
import seaborn as sns  # noqa
from ptpython.repl import embed  # noqa

from nvml import dn
from nvml.flearn.interfaces import KernelId
from nvml.rrun.interfaces import ModelFitData as mfd

PCA_TYPE = "pca_type"


def plot_best_sets(d: dict[KernelId, Path]):
    def make_one(kernel_id, path):
        df = (
            pl.read_parquet(path)
            .sort(mfd.explained_deviance, descending=True)
            .group_by(mfd.n_features, maintain_order=True)
            .first()
            .sort(mfd.n_features)
            .with_columns(
                pl.lit(kernel_id.kernel).alias(dn.kernel),
                pl.lit(kernel_id.scheme).alias(dn.scheme),
            )
            .with_columns(
                pl.concat_str(
                    [
                        pl.col(dn.kernel),
                        pl.col(dn.scheme),
                    ],
                    separator="_",
                ).alias(PCA_TYPE)
            )
        )
        return df

    paths = list(d.values())

    dfm = pl.concat([make_one(k, v) for k, v in d.items()])
    dfs = dfm.to_pandas()

    sns.scatterplot(
        dfs, x=mfd.n_features, y=mfd.explained_deviance, hue=PCA_TYPE
    )  # TODO: can use markers
    plt.show()

    # test groupby n_features, get the best in each group, then add all the stuff
    embed(globals(), locals(), vi_mode=True)
