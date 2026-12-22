import textwrap

import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns
from matplotlib.figure import Figure
from utils4plots.colors import DefaultColors

from nvml import dn
from nvml.artifact_utils.labels import label, pretty_term
from nvml.flearn.interfaces import KernelId
from nvml.rrun.model_types import ModelNames
from nvml.rrun.pca.eval_reg import PC_TOKEN, evaluate_pca_fexp
from nvml.rrun.results import ModelFitData as mfd

MARKER = "o"
FAMILY = "family"
EXPLAINED_DEVIANCE_CV = "explained_deviance_cv"
N_PCS = "n_pcs"
BEST_OVERALL = "best_overall"
EXPLICIT_ONLY = "explicit_only"

MAX_N = 8
GHOST_ALPHA = 0.35
KEY_POINTS = (4, 6, 8)
WRAP_WIDTH = 24
ANNOTATION_BBOX = dict(
    boxstyle="round,pad=0.3", facecolor="white", edgecolor="black", linewidth=0.5
)
FAMILY_COLOR = {
    BEST_OVERALL: DefaultColors.royal_azure,
    EXPLICIT_ONLY: DefaultColors.dim_grey,
}
KERNEL = "Kernel"
KERNEL_COLOR = {"sm": DefaultColors.indigo, "wl": DefaultColors.pacific}
FAMILY_LABEL = {
    BEST_OVERALL: "Explicit + graph PCs",
    EXPLICIT_ONLY: "Explicit only",
}


def composition_label(features: list[str], n_pcs: int) -> str:
    explicit = [pretty_term(f) for f in features if not f.startswith(PC_TOKEN)]
    text = " + ".join(explicit)
    if n_pcs:
        text += f" + {n_pcs} PCs"
    return textwrap.fill(text, WRAP_WIDTH)


def plot_pca_eval(
    summary: pl.DataFrame,
    reg_data: pl.DataFrame,
    random_state: int,
    n_splits: int = 10,
    model_name: ModelNames = "gamma",
    max_n: int = MAX_N,
) -> Figure:
    results = evaluate_pca_fexp(summary, reg_data, model_name, n_splits, random_state).filter(
        pl.col(mfd.n_features) <= max_n
    )
    selected_n = (
        results.filter(pl.col(FAMILY) == BEST_OVERALL)
        .sort(mfd.aic)
        .head(1)[mfd.n_features]
        .item()
    )

    fig, ax = plt.subplots()

    def draw_family(family: str):
        family_pdf = results.filter(pl.col(FAMILY) == family).to_pandas()
        color = FAMILY_COLOR[family]
        sns.lineplot(
            data=family_pdf,
            x=mfd.n_features,
            y=mfd.explained_deviance,
            ax=ax,
            color=color,
            marker=MARKER,
            linestyle="--",
            alpha=GHOST_ALPHA,
            legend=False,
        )
        sns.lineplot(
            data=family_pdf,
            x=mfd.n_features,
            y=EXPLAINED_DEVIANCE_CV,
            ax=ax,
            color=color,
            marker=MARKER,
            label=FAMILY_LABEL[family],
            legend=False,
        )

    for family in (EXPLICIT_ONLY, BEST_OVERALL):
        draw_family(family)

    best_overall = results.filter(pl.col(FAMILY) == BEST_OVERALL)

    def annotate_composition(n_features: int):
        row = best_overall.filter(pl.col(mfd.n_features) == n_features)
        if row.height == 0:
            return
        text = composition_label(row[mfd.features].item().to_list(), row[N_PCS].item())
        ax.annotate(
            text,
            xy=(n_features, row[EXPLAINED_DEVIANCE_CV].item()),
            xytext=(8, -48),
            textcoords="offset points",
            va="top",
            fontsize="x-small",
            color=FAMILY_COLOR[BEST_OVERALL],
            bbox=ANNOTATION_BBOX,
            arrowprops=dict(arrowstyle="-", color=FAMILY_COLOR[BEST_OVERALL], linewidth=0.5),
        )

    for n in KEY_POINTS:
        annotate_composition(n)

    ax.axvline(selected_n, color=FAMILY_COLOR[BEST_OVERALL], linestyle="--", linewidth=1)
    ax.text(
        selected_n,
        1.0,
        "Min. AIC",
        color=FAMILY_COLOR[BEST_OVERALL],
        ha="center",
        va="bottom",
        transform=ax.get_xaxis_transform(),
    )

    ax.set_xlabel("Number of features")
    ax.set_ylabel(f"Cross-validated {label(mfd.explained_deviance).lower()}")
    ax.legend(frameon=False, loc="upper left")
    return fig


def plot_pca_eval_compare(
    cells: list[tuple[KernelId, pl.DataFrame, pl.DataFrame]],
    random_state: int,
    n_splits: int = 10,
    model_name: ModelNames = "gamma",
    max_n: int = MAX_N,
) -> Figure:
    curves = []
    ceilings = []

    def add_cell(kid: KernelId, summary: pl.DataFrame, reg_data: pl.DataFrame):
        results = evaluate_pca_fexp(summary, reg_data, model_name, n_splits, random_state)
        best = results.filter(
            (pl.col(FAMILY) == BEST_OVERALL) & (pl.col(mfd.n_features) <= max_n)
        ).with_columns(pl.lit(kid.kernel).alias(dn.kernel))
        ceiling = results.filter(pl.col(FAMILY) == EXPLICIT_ONLY)[EXPLAINED_DEVIANCE_CV].max()
        curves.append(best)
        ceilings.append(ceiling)

    for kid, summary, reg_data in cells:
        add_cell(kid, summary, reg_data)

    kernel_names = {kernel: label(kernel) for kernel in KERNEL_COLOR}
    combined = (
        pl.concat(curves)
        .sort([dn.kernel, mfd.n_features])
        .with_columns(pl.col(dn.kernel).replace(kernel_names).alias(KERNEL))
    )
    explicit_ceiling = max(ceilings)

    fig, ax = plt.subplots()
    sns.lineplot(
        data=combined.to_pandas(),
        x=mfd.n_features,
        y=EXPLAINED_DEVIANCE_CV,
        hue=KERNEL,
        palette={label(kernel): color for kernel, color in KERNEL_COLOR.items()},
        marker=MARKER,
        ax=ax,
    )
    ax.axhline(explicit_ceiling, color=DefaultColors.dim_grey, linestyle=":", linewidth=1)
    ax.text(
        combined[mfd.n_features].min(),
        explicit_ceiling,
        "Explicit ceiling",
        color=DefaultColors.dim_grey,
        va="bottom",
        ha="left",
        fontsize="small",
    )

    ax.set_xlabel("Number of features")
    ax.set_ylabel(f"Cross-validated {label(mfd.explained_deviance).lower()}")
    ax.legend(frameon=False, loc="upper left")
    return fig
