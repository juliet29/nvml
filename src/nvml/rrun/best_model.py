from pathlib import Path
from typing import NamedTuple

import polars as pl
from loguru import logger
from utils4plans.io.file_types import read_json, write_json

from nvml.rrun.results import ModelFitData
from nvml.rrun.utils import replace_capped_features


class BestModel(NamedTuple):
    defn: str
    qoi: str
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
    def features_with_max_degree_capped(self):
        fs = replace_capped_features(self.features)
        return fs


def save_best_model(possible_models_path: Path, out_path: Path, criterion: str):
    mfd = ModelFitData
    descending = criterion == mfd.explained_deviance
    summary = pl.read_parquet(possible_models_path)
    row = summary.sort(criterion, descending=descending).head(1)
    assert row[mfd.converged].item()

    bm = BestModel(
        defn=row[mfd.defn].item(),
        qoi=row[mfd.qoi].item(),
        n_features=row[mfd.n_features].item(),
        features=row[mfd.features].item().to_list(),
        explained_deviance=row[mfd.explained_deviance].item(),
        aic=row[mfd.aic].item(),
        bic=row[mfd.bic].item(),
    )
    bm.save(out_path)

    logger.success(f"Best model ({criterion}): {bm.defn}")
