from enum import StrEnum, auto
from typing import get_args

import matplotlib
import matplotlib.pyplot as plt
import polars as pl  # noqa
import seaborn as sns
import xarray as xr
from ptpython.repl import embed

from nvml import dn
from nvml.artifact_utils.labels import label
from nvml.xr_helpers import CardinalWindDirectionBinNames as cbn


class Names(StrEnum):
    qoi = auto()
    val = "Value"
    sector = "Wind sector"


def facet_rows(df):
    g = sns.displot(
        data=df,
        x=Names.val,
        hue=Names.sector,
        col=Names.qoi,
        row=Names.sector,
    )


def plot_qoi_distrib(ds: xr.Dataset, test: bool = False):
    cbnl = list(get_args(cbn))
    cardinal_ds = ds.sel({dn.datetime: ds[dn.wind_sector].isin(cbnl)})
    df = (
        cardinal_ds.groupby(dn.wind_sector)
        .median()
        .to_array(dim=Names.qoi)
        .to_dataframe(name=Names.val)
        .reset_index()
        .assign(**{Names.qoi: lambda d: d[Names.qoi].map(label)})
        .rename(columns={dn.wind_sector: Names.sector})
    )

    ordered_sector_labels = [label(s) for s in cbnl]

    g = sns.displot(
        df,
        x=Names.val,
        hue=Names.sector,
        col=Names.qoi,
        kind="hist",
        # element="poly",
        element="step",
        # bins=34,
        common_bins=False,
        fill=False,
        hue_order=ordered_sector_labels,
        facet_kws=dict(sharex=False, sharey=False),
    )

    g.set_titles(col_template="{col_name}")

    if test:
        matplotlib.use("module://matplotlib-backend-kitty")
        plt.show()
        embed(globals(), locals(), vi_mode=True)
        breakpoint()

    return g.figure
