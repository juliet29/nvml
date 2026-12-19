from pathlib import Path
from typing import NamedTuple

import polars as pl
from utils4plans.io.file_types import read_json, write_json

from nvml.rrun.defn import add_lhs, combine_features
from nvml.rrun.results import ModelFitData
from nvml.rrun.utils import features_from_defn, qoi_from_defn, replace_capped_features


class BestModel(NamedTuple):
    defn: str
    n_features: int
    features: list[str]
    explained_deviance: float
    aic: float
    bic: float

    def save(self, path: Path) -> None:
        write_json(self._asdict(), path)

    @classmethod
    def load(cls, path: Path) -> "BestModel":
        return cls(**read_json(path))

    @property
    def defn_with_max_degree_capped(self):
        qoi = qoi_from_defn(self.defn)
        fs = replace_capped_features(features_from_defn(self.defn))
        return add_lhs(qoi, combine_features(fs))


def select_best_model(
    summary: pl.DataFrame, criterion: str = ModelFitData.aic
) -> BestModel:
    mfd = ModelFitData
    descending = criterion == mfd.explained_deviance
    row = summary.sort(criterion, descending=descending).head(1)
    assert row[mfd.converged].item()

    return BestModel(
        defn=row[mfd.defn].item(),
        n_features=row[mfd.n_features].item(),
        features=row[mfd.features].item().to_list(),
        explained_deviance=row[mfd.explained_deviance].item(),
        aic=row[mfd.aic].item(),
        bic=row[mfd.bic].item(),
    )
