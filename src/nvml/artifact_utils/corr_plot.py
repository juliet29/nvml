import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import polars.selectors as cs
import seaborn as sns

from nvml.artifact_utils.labels import label


def make_corr_plot(_df: pl.DataFrame):
    df = (
        _df.with_columns(cs.boolean().cast(pl.Int32)).select(cs.numeric()).rename(label)
    )

    corr = df.to_pandas().corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    f, ax = plt.subplots()

    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    g = sns.heatmap(
        corr,
        mask=mask,
        cmap=cmap,
        center=0,
        square=True,
        linewidths=0.5,
        # cbar_kws={"shrink": 0.5},
        annot=True,
        annot_kws={"size": 6},
        fmt=".2f",
    )
    g.set_xticklabels(g.get_xticklabels(), rotation=45, ha="right")
    g.set_yticklabels(g.get_yticklabels(), rotation=0)
    return g.figure
