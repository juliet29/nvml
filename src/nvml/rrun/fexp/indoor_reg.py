from pathlib import Path

from loguru import logger
from utils4plans.io import make_dir
from nvml import dn
import 

import polars as pl

from nvml.df_names import dfc
from nvml.rprep.col2 import QOIxFexp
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
# TODO condition on  windrward
# TODO condition on UI != 0
MN_MODELS = {"OLD": OLD_MODEL, "UPDATED": UPDATED_MODEL}

QUALITY = "quality"
QUALITY_CLASS_LABELS = ["High interzonal", "High uniformity", "High on both"]


def quality_tiers(df: pl.DataFrame, threshold_q: float) -> pl.DataFrame:
    # TODO: make this use polars
    high = df[df[dfc.intake] >= df[dfc.intake].quantile(threshold_q)].copy()
    iz_high = high[dfc.iz_ratio] >= high[dfc.iz_ratio].median()
    ui_high = high[dfc.ui] >= high[dfc.ui].median()
    high[QUALITY] = [
        3 if a and b else 1 if a else 2 if b else 0 for a, b in zip(iz_high, ui_high)
    ]
    # TODO study what this gives.. a whole dtaframe, filtered to intake quantile thats needed
    return high


def quality_reg(source: QOIxFexp, out_path: Path, threshold_q: float):
    df = source.reg_data(with_categorical=True)
    filtered_df = quality_tiers(df, threshold_q)  # pl.Series
    qoi = QUALITY
    # groups = [tuple(OLD_MODEL), tuple(UPDATED_MODEL)]
    # model_names = ["OLD", "UPDATED"]

    def run(n: str):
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
