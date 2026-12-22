import re
from typing import get_args

import polars as pl

from nvml.artifact_utils.labels import label
from nvml.constants import QOINames
from nvml.rrun.fexp.indoor_reg import MN_MODELS
from nvml.rrun.viz.viz_fexp_indoor_plans import select_progression

QOI_COLUMNS = list(get_args(QOINames))


def regression_feature_columns() -> list[str]:
    columns: list[str] = []
    for terms in MN_MODELS.values():
        for term in terms:
            match = re.fullmatch(r"standardize\((\w+)\)", term)
            raw = match.group(1) if match else term
            if raw not in columns:
                columns.append(raw)
    return columns


def tabulate_progression_plans(progression_df: pl.DataFrame) -> pl.DataFrame:
    rows = QOI_COLUMNS + regression_feature_columns()
    chosen = select_progression(progression_df)
    table = {"metric": [label(r) for r in rows]}
    for key, _, row in chosen:
        table[key] = [row[r] for r in rows]
    return pl.DataFrame(table)
