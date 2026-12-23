import polars as pl

from nvml import dfc
from nvml.artifact_utils.corr_plot import make_corr_plot
from nvml.artifact_utils.labels import label
from nvml.fexp.corr import find_uncorr_blocks


def plot_feature_corr(df: pl.DataFrame):
    coincidence = dfc.get_coincidence()
    ordered = df.select(pl.exclude(coincidence), *coincidence)
    return make_corr_plot(ordered)


def make_corr_block_table(df: pl.DataFrame, tau: float):
    blocks_dict = find_uncorr_blocks(df, tau)
    coincidence_rank = {dfc.ww: 0, dfc.lw: 1, dfc.sd: 2}

    def sort_key(feats: list[str]):
        pinned = [f for f in feats if f in coincidence_rank]
        if pinned:
            return (1, coincidence_rank[pinned[0]], "")
        return (0, 0, ", ".join(label(f) for f in sorted(feats)))

    rows = [
        {"block": block, "features": ", ".join(label(f) for f in sorted(feats))}
        for block, feats in sorted(blocks_dict.items(), key=lambda kv: sort_key(kv[1]))
    ]
    bdf = (
        pl.DataFrame(rows)
        .drop("block")
        .rename({"features": "Blocks of correlated features"})
    )
    return bdf
