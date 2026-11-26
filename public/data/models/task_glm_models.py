from pathlib import Path
from typing import Annotated

from cyclopts import App, Parameter
from loguru import logger

from nvml import DataPaths as dp
from nvml.rprep.collate import DataSpec, collate_data_from_files
import polars as pl
from utils4plans.io import make_dir

from nvml.df_names import dfc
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
from nvml.rrun.run import binomial_model, gaussian_model, multinomial_model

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
    threshold_q: float = 0.75,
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


@glm.command()
def gold_standard(
    threshold_q: float = 0.75,
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
    out: Path = dp.reg.run_v1,
):
    df = collate_data_from_files(data_spec).to_pandas()
    high = df[df[dfc.intake] >= df[dfc.intake].quantile(threshold_q)].copy()
    iz_high = high[dfc.iz_ratio] >= high[dfc.iz_ratio].median()
    ui_high = high[dfc.ui] >= high[dfc.ui].median()
    high["quality"] = [
        3 if a and b else 1 if a else 2 if b else 0 for a, b in zip(iz_high, ui_high)
    ]
    features = [f for f in CORE_FEATURES if f != dfc.ww]
    result = multinomial_model(
        add_lhs("quality", combine_features(features)), high
    ).fit(disp=False)
    logger.info(
        f"gold-standard multinomial: pseudo_r2={result.prsquared:.3f} "
        f"aic={result.aic:.1f} n={len(high)}"
    )

    class_names = ["iz_hi", "ui_hi", "both_hi"]
    coef = result.params
    pvals = result.pvalues
    coef.columns = class_names
    pvals.columns = class_names
    rows = [
        {
            "class": cls,
            "feature": feature,
            "coef": float(coef.loc[feature, cls]),
            "p_value": float(pvals.loc[feature, cls]),
        }
        for feature in coef.index
        for cls in class_names
    ]
    p = out / f"gold_standard_multinomial_coeffs_{time_id()}.csv"
    make_dir(p)
    pl.from_dicts(rows).write_csv(p)
    logger.success(f"Saved to {p}")


@glm.command()
def stage2_compare(
    threshold_q: float = 0.75,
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
