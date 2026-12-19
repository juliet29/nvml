from pathlib import Path
from typing import Annotated, get_args

import h5py
import numpy as np
import polars as pl
from cyclopts import App, Parameter
from loguru import logger

from nvml import DataPaths as dp
from nvml import dn
from nvml._study.config.cstore import CONFIGS_DICT
from nvml.df_names import dfc
from nvml.flearn.pca.make_pca import PCAId, PCANames
from nvml.io import get_ambient_ds_from_cfg
from nvml.rprep.collate import DataSpec, collate_data_from_files
from nvml.xr_helpers import WindDirectionBinNames, add_wind_sector_coord
from nvml.artifact_utils.labels import pretty_term
from nvml.rrun.defn import add_lhs, baseline_rhs, combine_features, pca_rhs
from nvml.rrun.results import get_model_summary_data
from nvml.rrun.run import gamma_model
from nvml.settings import settings
from nvml.artifact_utils.typst_table import save_typst_table, save_typst_values

tables = App("tables")


def _stars(p: float) -> str:
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def _reg_spec(data_spec: DataSpec, n_pcs: int):
    return data_spec._replace(
        cluster_path=dp.kern.v2.clusters_h5, k=4, num_pcs=n_pcs
    )

REG = dp.reg.v4
default_data_spec = DataSpec(
    fexp_const=REG.const_features,
    fexp_wdep=REG.wdep_features,
    pca=dp.kern.v2.pca_h5,
    qoi=REG.flow_qoi_dataset,
    wind_drn="N",
    kernel="wl",
    label_scheme="int_ext",
    num_pcs=5,
)


@tables.command()
def corr(
    out: Path = settings.results_path("feature_qoi_corr", ext="typ"),
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
):
    df = collate_data_from_files(data_spec)
    cols = dfc.get_features() + dfc.get_qois()
    numeric = df.select(cols).with_columns(
        [pl.col(c).cast(pl.Int8) for c in dfc.get_coincidence()]
    )
    corr_pd = numeric.to_pandas().corr().round(2).reset_index(names="feature")
    corr_df = pl.from_pandas(corr_pd)

    with pl.Config(tbl_cols=-1, tbl_rows=-1, tbl_width_chars=240):
        logger.info(f"Feature / QOI correlation matrix ({df.height} rows):\n{corr_df}")

    save_typst_table(
        corr_df,
        out,
        caption="Correlation between explicit features and quantities of interest",
        label="feature-qoi-corr-table",
    )


@tables.command()
def wind_dir(
    out: Path = settings.results_path("wind_dir_dist", ext="typ"),
    graph_cfg: str = "msd_aug20",
):
    ads = add_wind_sector_coord(get_ambient_ds_from_cfg(CONFIGS_DICT[graph_cfg]))
    sectors = pl.Series(dfc.wind_sector, ads[dn.wind_sector].values)
    total = sectors.len()
    order = list(get_args(WindDirectionBinNames))
    counts = sectors.value_counts()
    pct = {row[dfc.wind_sector]: row["count"] / total * 100 for row in counts.iter_rows(named=True)}
    table = pl.DataFrame(
        {
            "direction": order,
            "percent_of_hours": [round(pct.get(s, 0.0), 1) for s in order],
        }
    )
    logger.info(f"wind direction distribution:\n{table}")
    save_typst_values(
        {"n_hours": total}, settings.results_path("wind_dir_meta", ext="typ")
    )
    save_typst_table(
        table, out,
        caption="Share of simulated hours by incident wind direction",
        label="wind-dir-dist",
    )


@tables.command()
def pca(
    variance_target: float = 0.80,
    n_report: int = 5,
    out: Path = settings.path_to_results / "mods.typ",
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
):
    pca_id = PCAId(data_spec.kernel, data_spec.label_scheme)
    with h5py.File(data_spec.pca, "r") as f:
        eigenvalues = np.array(f[pca_id.name][PCANames.eigenvalues])
    cumulative = np.cumsum(np.sort(eigenvalues)[::-1] / eigenvalues.sum())
    n_for_target = int(np.searchsorted(cumulative, variance_target) + 1)

    df = collate_data_from_files(_reg_spec(data_spec, n_report)).to_pandas()
    base = baseline_rhs()
    baseline = add_lhs(dfc.intake, base)
    with_pca = add_lhs(dfc.intake, combine_features([base, pca_rhs(n_report)]))
    base_summary = get_model_summary_data("base", gamma_model(baseline, df).fit())
    pca_summary = get_model_summary_data("pca", gamma_model(with_pca, df).fit())

    values = {
        f"n_pca_var{int(variance_target * 100)}": n_for_target,
        "intake_baseline_pseudo_r2": base_summary["pseudo_r2"],
        "intake_baseline_expl_dev": base_summary["explained_deviance"],
        f"intake_pca{n_report}_pseudo_r2": pca_summary["pseudo_r2"],
        f"intake_pca{n_report}_expl_dev": pca_summary["explained_deviance"],
    }
    logger.info(
        f"{pca_id.name}: {n_for_target} PCs reach {variance_target:.0%} variance "
        f"(top {n_report} PCs reach {cumulative[n_report - 1]:.1%})"
    )
    save_typst_values(values, out)


@tables.command()
def reg_table(
    out: Path = settings.results_path("reg_table_north_intake", ext="typ"),
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
    n_pcs: int = 5,
):
    df = collate_data_from_files(_reg_spec(data_spec, n_pcs)).to_pandas()
    base = baseline_rhs()
    specs = {
        "Baseline": base,
        "+ PCA (5)": combine_features([base, pca_rhs(n_pcs)]),
        "+ Clusters": combine_features([base, "C(cluster)"]),
    }
    fitted = {
        name: gamma_model(add_lhs(dfc.intake, rhs), df).fit()
        for name, rhs in specs.items()
    }

    terms = []
    for m in fitted.values():
        for t in m.params.index:
            if t not in terms:
                terms.append(t)

    def cell(m, t):
        if t not in m.params.index:
            return ""
        return f"{np.exp(m.params[t]):.2f}{_stars(m.pvalues[t])} ({m.bse[t]:.2f})"

    rows = [
        {"term": pretty_term(t), **{n: cell(m, t) for n, m in fitted.items()}}
        for t in terms
    ]

    def fit_row(name, fn):
        return {"term": name, **{n: fn(m) for n, m in fitted.items()}}

    rows.append(fit_row("N", lambda m: str(int(m.nobs))))
    rows.append(
        fit_row("Explained deviance", lambda m: f"{1 - m.deviance / m.null_deviance:.3f}")
    )
    rows.append(fit_row("AIC", lambda m: f"{m.aic:.1f}"))
    rows.append(fit_row("Pseudo R-squared", lambda m: f"{m.pseudo_rsquared():.3f}"))

    save_typst_table(
        pl.from_dicts(rows),
        out,
        caption=(
            "Gamma GLM of intake (North wind). Exponentiated coefficients, "
            "log-scale standard errors in parentheses. * p<0.1, ** p<0.05, *** p<0.01."
        ),
        label="reg-north-intake",
    )


@tables.command()
def fit_table(
    out: Path = settings.results_path("fit_comparison_intake", ext="typ"),
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
    n_pca80: int = 68,
):
    df = collate_data_from_files(_reg_spec(data_spec, n_pca80)).to_pandas()
    base = baseline_rhs()
    specs = {
        "Baseline": base,
        "+ Clusters": combine_features([base, "C(cluster)"]),
        "+ PCA (5)": combine_features([base, pca_rhs(5)]),
        "+ PCA (80% var)": combine_features([base, pca_rhs(n_pca80)]),
    }

    def summarize(name, rhs):
        m = gamma_model(add_lhs(dfc.intake, rhs), df).fit()
        return {
            "model": name,
            "N": int(m.nobs),
            "explained deviance": round(1 - m.deviance / m.null_deviance, 3),
            "AIC": round(m.aic, 1),
            "pseudo R-squared": round(m.pseudo_rsquared(), 3),
        }

    rows = [summarize(name, rhs) for name, rhs in specs.items()]
    save_typst_table(
        pl.from_dicts(rows),
        out,
        caption="Intake model fit: baseline vs. learned-feature augmentations (North).",
        label="fit-comparison-intake",
    )
