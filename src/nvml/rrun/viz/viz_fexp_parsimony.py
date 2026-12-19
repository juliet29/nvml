import textwrap

import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns
from matplotlib.axes import Axes
from ptpython.repl import embed  # noqa
from utils4plots.colors import DefaultColors

from nvml.rrun.results import ModelFitData as mfd
from nvml.artifact_utils.labels import label, pretty_term

MARKER = "o"
DEVIANCE_COLOR = DefaultColors.sky_blue
AIC_COLOR = DefaultColors.royal_azure


def key_point_annotation(data: pl.DataFrame, n_features: int, wrap_width: int = 25):
    row = data.filter(pl.col(mfd.n_features) == n_features)
    ed = row[mfd.explained_deviance].item()
    features = [pretty_term(f) for f in row[mfd.features].item().to_list()]
    feat_text = (
        "none"
        if not features
        else textwrap.fill(" + ".join(features).capitalize(), wrap_width)
    )
    d2_text = rf"$D^2$={ed:.2f}"
    return (n_features, ed), feat_text, d2_text


def annotate_key_point(
    ax: Axes, data: pl.DataFrame, n_features: int, color: str = DEVIANCE_COLOR
):
    xy, feat_text, d2_text = key_point_annotation(data, n_features)
    bbox = dict(
        boxstyle="round,pad=0.3", facecolor="white", edgecolor="black", linewidth=0.5
    )
    OFFSETS = {3: (-180, 15), 5: (15, -150)}
    X, Y = OFFSETS.get(n_features, (15, 15))
    ax.annotate(
        f"{feat_text}\n{d2_text}",
        xy=xy,
        xytext=(X, Y),
        textcoords="offset points",
        va="bottom",
        color=color,
        bbox=bbox,
        arrowprops=dict(arrowstyle="-", color=color, linewidth=0.5),
    )


def plot_top_parsimony(df: pl.DataFrame):
    data = df.filter(
        pl.col(mfd.explained_deviance)
        == pl.col(mfd.explained_deviance).max().over(mfd.n_features)
    ).select(mfd.n_features, mfd.explained_deviance, mfd.bic, mfd.aic, mfd.features)

    selected_n = data.sort(mfd.aic).head(1)[mfd.n_features].item()

    pdf = data.to_pandas()

    fig, ax1 = plt.subplots()

    sns.lineplot(
        data=pdf,
        x=mfd.n_features,
        y=mfd.explained_deviance,
        ax=ax1,
        color=DEVIANCE_COLOR,
        legend=False,
        marker=MARKER,
    )
    ax1.set_ylabel(label(mfd.explained_deviance), color=DEVIANCE_COLOR)

    ax2 = ax1.twinx()
    sns.lineplot(
        data=pdf,
        x=mfd.n_features,
        y=mfd.aic,
        ax=ax2,
        color=AIC_COLOR,
        legend=False,
        marker=MARKER,
    )
    ax2.set_ylabel(mfd.aic.upper(), color=AIC_COLOR)
    ax2.spines["right"].set_visible(True)

    ax1.axvline(selected_n, color=AIC_COLOR, linestyle="--", linewidth=1)
    ax1.text(
        selected_n,
        1.0,
        "Min. AIC",
        color=AIC_COLOR,
        ha="center",
        va="bottom",
        transform=ax1.get_xaxis_transform(),
    )

    ax1.set_xlabel("Number of features")

    for n in (1, 2, 3, 5):
        annotate_key_point(ax1, data, n)

    return fig

    # plt.show()
    #
    # embed(globals(), locals(), vi_mode=True)
    #
    # pass
