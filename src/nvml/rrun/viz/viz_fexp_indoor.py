import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns

from nvml import dn
from nvml.artifact_utils.labels import pretty_term
from nvml.rrun.fexp.indoor_reg import QUALITY_CLASS_LABELS


def stars(p: float) -> str:
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def quality_coef_frames(coeff_df: pl.DataFrame, mn_model_key: str):
    df = coeff_df.filter(
        pl.col(dn.label) == mn_model_key
    )  # THIS IS THE SOURCE OF TRUTH FOR ALL ELSE

    log_odds = result.params.drop(index="Intercept").copy()
    pvals = result.pvalues.drop(index="Intercept").copy()
    log_odds.columns = QUALITY_CLASS_LABELS
    pvals.columns = QUALITY_CLASS_LABELS

    pretty_rows = [pretty_term(f) for f in log_odds.index]
    log_odds.index = pretty_rows
    pvals.index = pretty_rows

    odds = np.exp(log_odds)
    odds_text = odds.apply(lambda col: col.map(lambda v: f"{v:.2f}"))
    star_text = pvals.apply(lambda col: col.map(stars))
    annot = odds_text + star_text
    return log_odds, odds, annot


def odds_plot(df: pl.DataFrame, mn_model_key: str):
    log_odds, _, annot = quality_coef_frames(df, mn_model_key)

    vmax = float(np.abs(log_odds.to_numpy()).max())
    fig, ax = plt.subplots(
        figsize=(5.5, 0.55 * len(log_odds) + 1.6), layout="constrained"
    )
    sns.heatmap(
        log_odds,
        ax=ax,
        cmap=sns.diverging_palette(230, 20, as_cmap=True),
        center=0,
        vmin=-vmax,
        vmax=vmax,
        annot=annot.to_numpy(),
        fmt="",
        annot_kws={"fontsize": 8},
        linewidths=0.5,
        cbar_kws={"label": "Odds ratio"},
    )
    cbar = ax.collections[0].colorbar
    assert cbar
    ticks = [t for t in np.log([0.25, 0.5, 1, 2, 4]) if abs(t) <= vmax]
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f"{np.exp(t):g}" for t in ticks])
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
    return fig
