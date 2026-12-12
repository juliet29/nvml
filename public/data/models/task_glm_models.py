from pathlib import Path
from typing import Annotated

import polars as pl
from cyclopts import App, Parameter
from loguru import logger
from utils4plans.io import make_dir

from nvml import DataPaths as dp
from nvml.df_names import dfc
from nvml.rprep.collate import DataSpec, collate_data_from_files
from nvml.rrun.defn import (
    CORE_FEATURES,
    add_lhs,
    block_powerset,
    combine_features,
    core_powerset,
    pca_rhs,
    qoi_tier_defns,
)
from nvml.rrun.make_summary import coeff_and_sumamry_save, time_id
from nvml.rrun.quality import (
    fit_quality,
    quality_coef_frames,
    quality_summary,
    quality_tiers,
    quality_variant_rhs,
)
from nvml.rrun.run import binomial_model, gaussian_model

glm = App("glm")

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


@glm.command()
def make(
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
    out: Path = dp.reg.run_v1,
):
    df = collate_data_from_files(data_spec).to_pandas()
    defns, batch_name = qoi_tier_defns(data_spec.num_pcs)
    logger.info(f"Fitting {len(defns)} models for batch '{batch_name}'")
    coeff_and_sumamry_save(df, batch_name, defns, out)
    logger.success(f"Saved batch '{batch_name}' to {out}")


@glm.command()
def powerset(
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
    out: Path = dp.reg.run_v1,
):
    df = collate_data_from_files(data_spec).to_pandas()
    for defns, batch_name in [
        core_powerset(dfc.intake),
        block_powerset(dfc.intake),
    ]:
        logger.info(f"Fitting {len(defns)} models for batch '{batch_name}'")
        coeff_and_sumamry_save(df, batch_name, defns, out)
        logger.success(f"Saved batch '{batch_name}' to {out}")


@glm.command()
def two_part(
    threshold_q: float = 0.60,
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
    out: Path = dp.reg.run_v1,
):
    df = collate_data_from_files(data_spec).to_pandas()
    threshold = df[dfc.intake].quantile(threshold_q)
    df["high_intake"] = (df[dfc.intake] >= threshold).astype(int)
    high = df[df["high_intake"] == 1]
    low = df[df["high_intake"] == 0]
    logger.info(
        f"high intake threshold (q={threshold_q})={threshold:.3f}: "
        f"{len(high)}/{len(df)} plans | windward precondition: "
        f"high={high[dfc.ww].mean():.1%} vs low={low[dfc.ww].mean():.1%}"
    )

    conditional_features = [f for f in CORE_FEATURES if f != dfc.ww]
    stage1 = add_lhs("high_intake", combine_features(conditional_features))
    stage2 = add_lhs(dfc.iz_ratio, combine_features(conditional_features))

    coeff_and_sumamry_save(
        df, "two_part_s1_intake_binomial", [stage1], out,
        model_fn=binomial_model, drop_nonpositive=False,
    )
    coeff_and_sumamry_save(
        high, "two_part_s2_iz_gaussian", [stage2], out,
        model_fn=gaussian_model, drop_nonpositive=False,
    )


def _collate_for_variant(variant: str, k: int, n_pcs: int, data_spec: DataSpec):
    spec = data_spec._replace(num_pcs=n_pcs)
    if "cluster" in variant:
        spec = spec._replace(cluster_path=dp.kern.v2.clusters_h5, k=k)
    return collate_data_from_files(spec).to_pandas()


@glm.command()
def quality_coeffs(
    variant: str = "explicit",
    k: int = 4,
    threshold_q: float = 0.60,
    n_pcs: int = 5,
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
    out: Path = dp.reg.run_v1,
):
    df = _collate_for_variant(variant, k, n_pcs, data_spec)
    tiers = quality_tiers(df, threshold_q)
    result = fit_quality(tiers, quality_variant_rhs(variant, n_pcs))
    logger.info(f"{variant}: {quality_summary(result)}")

    _, odds, annot = quality_coef_frames(result)
    with pl.Config(
        tbl_rows=-1,
        tbl_cols=-1,
        tbl_hide_dataframe_shape=True,
        tbl_formatting="ASCII_MARKDOWN",
    ):
        logger.info(
            f"\nOdds ratios vs 'neither' — {variant}\n"
            + str(pl.from_pandas(annot.reset_index(names="feature")))
        )

    p = out / f"quality_odds_{variant.replace('+', '_')}_{time_id()}.csv"
    make_dir(p)
    pl.from_pandas(odds.reset_index(names="feature")).write_csv(p)
    logger.success(f"Saved to {p}")


def _quality_compare_rows(threshold_q: float, n_pcs: int, ks, data_spec: DataSpec):
    def fit_variant(variant: str, df, rhs: str):
        tiers = quality_tiers(df, threshold_q)
        return {"variant": variant, **quality_summary(fit_quality(tiers, rhs))}

    base = collate_data_from_files(data_spec._replace(num_pcs=n_pcs)).to_pandas()
    rows = [
        fit_variant("explicit", base, quality_variant_rhs("explicit", n_pcs)),
        fit_variant("pca", base, quality_variant_rhs("pca", n_pcs)),
        fit_variant("explicit+pca", base, quality_variant_rhs("explicit+pca", n_pcs)),
    ]
    for k in ks:
        spec = data_spec._replace(cluster_path=dp.kern.v2.clusters_h5, k=k, num_pcs=n_pcs)
        try:
            df_k = collate_data_from_files(spec).to_pandas()
        except KeyError:
            logger.warning(f"No clusters for k={k}; skipping")
            continue
        rows.append(
            fit_variant(f"cluster_k{k}", df_k, quality_variant_rhs("cluster", n_pcs))
        )
        rows.append(
            fit_variant(
                f"explicit+cluster_k{k}",
                df_k,
                quality_variant_rhs("explicit+cluster", n_pcs),
            )
        )
    return rows


def _print_quality_comparison(table: pl.DataFrame):
    fmt = table.select(
        pl.col("variant"),
        pl.col("explained_deviance").round(3).cast(pl.Utf8).alias("McFadden D2"),
        pl.col("aic").round(1).cast(pl.Utf8).alias("AIC"),
        pl.col("bic").round(1).cast(pl.Utf8).alias("BIC"),
        pl.col("n").cast(pl.Utf8).alias("N"),
        pl.col("converged").cast(pl.Utf8).alias("converged"),
    )
    variants = fmt["variant"].to_list()
    wide = fmt.drop("variant").transpose(
        include_header=True, header_name="metric", column_names=variants
    )
    with pl.Config(
        tbl_rows=-1,
        tbl_cols=-1,
        tbl_hide_dataframe_shape=True,
        tbl_formatting="ASCII_MARKDOWN",
    ):
        logger.info(
            "\nQuality model comparison (multinomial, high-intake)\n" + str(wide)
        )
    best = table.sort("aic").row(0, named=True)
    logger.success(
        f"Best by AIC: {best['variant']} "
        f"(AIC={best['aic']:.1f}, McFadden D2={best['explained_deviance']:.3f})"
    )


@glm.command()
def quality_report(
    threshold_q: float = 0.60,
    n_pcs: int = 5,
    ks: tuple[int, ...] = (3, 4, 5),
    refresh: bool = False,
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
    cache: Path = dp.reg.run_v1 / "quality_multinomial_compare.csv",
):
    if cache.exists() and not refresh:
        table = pl.read_csv(cache)
        logger.info(f"Loaded cached comparison from {cache}")
    else:
        table = pl.from_dicts(_quality_compare_rows(threshold_q, n_pcs, ks, data_spec))
        make_dir(cache)
        table.write_csv(cache)
        logger.success(f"Computed and cached comparison to {cache}")
    _print_quality_comparison(table)


@glm.command()
def stage2_compare(
    threshold_q: float = 0.60,
    k: int = 4,
    n_pcs: int = 5,
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
    out: Path = dp.reg.run_v1,
):
    spec = data_spec._replace(cluster_path=dp.kern.v2.clusters_h5, k=k, num_pcs=n_pcs)
    df = collate_data_from_files(spec).to_pandas()
    threshold = df[dfc.intake].quantile(threshold_q)
    high = df[df[dfc.intake] >= threshold]
    logger.info(f"stage-2 comparison on {len(high)} high-intake plans")

    explicit = combine_features([f for f in CORE_FEATURES if f != dfc.ww])
    variants = {
        "explicit": explicit,
        "explicit+pca": combine_features([explicit, pca_rhs(n_pcs)]),
        "explicit+cluster": combine_features([explicit, "C(cluster)"]),
    }
    defns = [
        add_lhs(qoi, rhs)
        for qoi in [dfc.iz_ratio, dfc.ui]
        for rhs in variants.values()
    ]
    p1, _ = coeff_and_sumamry_save(
        high, "two_part_stage2_compare", defns, out,
        model_fn=gaussian_model, drop_nonpositive=False,
    )
    with pl.Config(tbl_rows=-1, fmt_str_lengths=90, tbl_width_chars=160):
        logger.info(
            "\n"
            + str(pl.read_csv(p1).select(["defn", "explained_deviance", "pseudo_r2", "aic"]))
        )


@glm.command()
def powerset_iz(
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
    out: Path = dp.reg.run_v1,
):
    df = collate_data_from_files(data_spec).to_pandas()
    for defns, batch_name in [
        core_powerset(dfc.iz_ratio),
        block_powerset(dfc.iz_ratio),
    ]:
        logger.info(f"Fitting {len(defns)} gaussian models for batch '{batch_name}'")
        coeff_and_sumamry_save(
            df, batch_name, defns, out, model_fn=gaussian_model, drop_nonpositive=False
        )
        logger.success(f"Saved batch '{batch_name}' to {out}")
