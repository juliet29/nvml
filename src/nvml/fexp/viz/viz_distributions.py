import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from nvml.labels import label


def plot_feature_distributions(df: pl.DataFrame, features: list[str]):
    ncol = 3
    nrow = int(np.ceil(len(features) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow))
    flat = axes.flatten()

    def panel(ax, feature: str):
        values = df[feature]
        if df.schema[feature] == pl.Boolean:
            values = values.cast(pl.Int8)
        ax.hist(values.to_numpy(), bins=30, edgecolor="white")
        ax.set_title(label(feature))

    for ax, feature in zip(flat, features):
        panel(ax, feature)
    for ax in flat[len(features) :]:
        ax.axis("off")
    fig.tight_layout()
    return fig
