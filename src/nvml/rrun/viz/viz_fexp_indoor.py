import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns

from nvml import dn
from nvml.artifact_utils.labels import pretty_term
from nvml.rrun.fexp.indoor_reg import QUALITY_CLASS_LABEL_BY_ID, MnModelKey
from nvml.rrun.results import CoeffData as cd
from nvml.rrun.results import ModelFitData as mfd

def stars(p: float) -> str:
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def quality_coef_frames(coeff_df: pl.DataFrame, mn_model_key: MnModelKey):
    df = coeff_df.filter(pl.col(dn.label) == mn_model_key).filter(
        pl.col(cd.term) != cd.intercept
    )
    ordered_class_ids = sorted(QUALITY_CLASS_LABEL_BY_ID, key=int)
    label_by_position = {
        str(position): QUALITY_CLASS_LABEL_BY_ID[class_id]
        for position, class_id in enumerate(ordered_class_ids)
    }
    positions = sorted(df[cd.mn_class].unique().to_list(), key=int)

    def frame_by_class(value_col: str):
        wide = (
            df.pivot(on=cd.mn_class, index=cd.term, values=value_col)
            .to_pandas()
            .set_index(cd.term)[positions]
        )
        wide.columns = [label_by_position[p] for p in positions]
        wide.index = [pretty_term(t) for t in wide.index]
        return wide

    log_odds = frame_by_class(cd.coeff)
    pvals = frame_by_class(cd.pval)
    odds = np.exp(log_odds)
    annot = odds.map(lambda v: f"{v:.2f}") + pvals.map(stars)
    return log_odds, odds, annot


def plot_indoor_odds(df: pl.DataFrame, mn_model_key: MnModelKey):
    log_odds, _, annot = quality_coef_frames(df, mn_model_key)

    model_df = df.filter(pl.col(dn.label) == mn_model_key)
    pseudo_r2 = model_df[mfd.pseudo_r2].unique().first()
    aic = model_df[mfd.aic].unique().first()
    bic = model_df[mfd.bic].unique().first()
    fit_label = (
        rf"$R^2_{{\mathrm{{McF}}}}$ = {pseudo_r2:.2f}    "
        rf"AIC = {aic:.0f}    BIC = {bic:.0f}"
    )

    vmax = float(np.abs(log_odds.to_numpy()).max())
    n_columns = log_odds.shape[1]
    fig, ax = plt.subplots(
        figsize=(2.6 + 1.35 * n_columns, 0.55 * len(log_odds) + 1.6),
        layout="constrained",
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
    ax.text(
        0.0,
        1.02,
        fit_label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
    )
    return fig
