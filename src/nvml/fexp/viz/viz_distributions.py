import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from nvml.df_names import dfc
from nvml.artifact_utils.labels import label


def plot_feature_distributions(
    df: pl.DataFrame,
    feature_groups: dict[str, list[str]] = dfc.get_feature_groups(),
    ncol: int = 3,
):
    rows_per_group = [
        int(np.ceil(len(feats) / ncol)) for feats in feature_groups.values()
    ]
    fig = plt.figure(figsize=(4 * ncol, 3 * sum(rows_per_group)))
    subfigs = fig.subfigures(
        len(feature_groups), 1, squeeze=False, height_ratios=rows_per_group, hspace=0.08
    )

    def draw_panel(ax, feature: str):
        values = df[feature]
        if df.schema[feature] == pl.Boolean:
            values = values.cast(pl.Int8)
        ax.hist(values.to_numpy(), bins=30, edgecolor="white")
        ax.set_title(label(feature))

    def draw_group(subfig, group_name: str, feats: list[str]):
        subfig.suptitle(group_name, fontweight="bold", x=0.02, ha="left")
        nrow = int(np.ceil(len(feats) / ncol))
        axes = subfig.subplots(nrow, ncol, squeeze=False).flatten()
        for ax, feature in zip(axes, feats):
            draw_panel(ax, feature)
        for ax in axes[len(feats) :]:
            ax.axis("off")

    for subfig, (group_name, feats) in zip(subfigs.flatten(), feature_groups.items()):
        draw_group(subfig, group_name, feats)
    return fig
