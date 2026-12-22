from pathlib import Path
from typing import Literal

import polars as pl
from loguru import logger
from utils4plans.io import make_dir

from nvml import dn
from nvml.df_names import dfc
from nvml.rprep.reg_sources import QOIxFexp
from nvml.rrun.run import run_one_or_more_reg

OLD_MODEL = [
    f"standardize({dfc.num_paths})",
    f"standardize({dfc.degree_dom_node})",
    f"standardize({dfc.avg_path_length})",
    f"standardize({dfc.max_degree_capped})",
    f"standardize({dfc.area})",
]

UPDATED_MODEL = [
    f"standardize({dfc.num_paths})",
    f"standardize({dfc.degree_dom_node})",
    f"standardize({dfc.len_shortest_path})",
    f"standardize({dfc.max_degree_capped})",  # TODO: treat as continious in multimodal
    f"standardize({dfc.num_rooms})",
    f"standardize({dfc.fraction_connected_nodes})",
]
MnModelKey = Literal["OLD", "UPDATED"]
MN_MODELS: dict[MnModelKey, list[str]] = {"OLD": OLD_MODEL, "UPDATED": UPDATED_MODEL}

QUALITY_CLASS_LABEL_BY_ID = {
    "1": "High interzonal",
    "2": "High uniformity",
    "3": "High on both",
}


def quality_tiers(df: pl.DataFrame, threshold_q: float) -> pl.DataFrame:
    intake_cutoff = df[dfc.intake].quantile(threshold_q)
    high = (
        df.filter(pl.col(dfc.intake) >= intake_cutoff)
        .filter(pl.col(dfc.ui) != 0)
        .filter(pl.col(dfc.ww))
    )
    iz_high = pl.col(dfc.iz_ratio) >= high[dfc.iz_ratio].median()
    ui_high = pl.col(dfc.ui) >= high[dfc.ui].median()
    return high.with_columns(
        pl.when(iz_high & ui_high)
        .then(3)
        .when(iz_high)
        .then(1)
        .when(ui_high)
        .then(2)
        .otherwise(0)
        .alias(dn.indoor_quality)
    )


def indoor_reg_with_coeffs(source: QOIxFexp, out_path: Path, threshold_q: float):
    df = source.reg_data(with_categorical=True)
    filtered_df = quality_tiers(df, threshold_q)  # pl.Series
    qoi = dn.indoor_quality

    def run(n: MnModelKey):
        group = [tuple(MN_MODELS[n])]
        res_df = run_one_or_more_reg(
            qoi,  # pyright: ignore[reportArgumentType]
            filtered_df,
            group,
            out_path,
            with_coeffs=True,
            test=False,
            save=False,
            model_name="multinomial",
        )
        assert res_df is not None
        return res_df.with_columns(pl.lit(n).alias(dn.label))

    dfs = [run(n) for n in MN_MODELS.keys()]
    make_dir(out_path)
    pl.concat(dfs).write_parquet(out_path)
    logger.success(f"Saved all multinomial coeffs to {out_path}")

    # result = fit_quality(tiers, quality_variant_rhs(variant, n_pcs))
    # log_odds, _, annot = quality_coef_frames(result)
    pass
