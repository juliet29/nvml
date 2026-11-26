import matplotlib.pyplot as plt  # noqa
import numpy as np
import polars as pl  # noqa
import polars.selectors as cs  # noqa
import seaborn as sns  # noqa

from nvml.df_names import dfc  # noqa
from nvml.labels import label


def plot_corr(
    df: pl.DataFrame, drop_qoi: bool = True
):  # this can be reusable for other corr plots, ie the one where well check qoi corr for all wind dirs..
    # possibly drop qoi data
    if drop_qoi:
        df = df.drop(dfc.get_qois())

    corr = df.to_pandas().corr(numeric_only=True).rename(index=label, columns=label)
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


def plot_group_corr(df: pl.DataFrame, features: list[str], title: str):
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sub = df.select(features).with_columns(
        [pl.col(c).cast(pl.Int8) for c in features if df.schema[c] == pl.Boolean]
    )
    corr = sub.to_pandas().corr().rename(index=label, columns=label)
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(1.2 + 0.9 * len(features), 1 + 0.8 * len(features)))
    sns.heatmap(
        corr, ax=ax, mask=mask, cmap=cmap, center=0, vmin=-1, vmax=1,
        square=True, linewidths=0.5, annot=True, cbar=False, fmt=".2f",
    )
    ax.set_title(title)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    return fig


def plot_feature_qoi_corr(df: pl.DataFrame, features: list[str], qois: list[str]):
    sub = df.select(features + qois).with_columns(
        [pl.col(c).cast(pl.Int8) for c in features if df.schema[c] == pl.Boolean]
    )
    corr = (
        sub.to_pandas().corr().loc[features, qois].rename(index=label, columns=label)
    )
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    fig, ax = plt.subplots(figsize=(1.6 * len(qois) + 2, 0.5 * len(features) + 1))
    sns.heatmap(
        corr, ax=ax, cmap=cmap, center=0, vmin=-1, vmax=1, annot=True, fmt=".2f"
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    return fig


def plot_feature_distributions(df: pl.DataFrame, features: list[str]):
    ncol = 3
    nrow = int(np.ceil(len(features) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow))
    flat = axes.flatten()

    def panel(ax, feature: str):
        values = df[feature]
        if df.schema[feature] == pl.Boolean:
            values = values.cast(pl.Int8)
        ax.hist(values.to_numpy(), bins=30, color="steelblue", edgecolor="white")
        ax.set_title(label(feature))

    for ax, feature in zip(flat, features):
        panel(ax, feature)
    for ax in flat[len(features):]:
        ax.axis("off")
    fig.tight_layout()
    return fig
