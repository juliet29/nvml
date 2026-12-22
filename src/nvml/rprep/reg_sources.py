from pathlib import Path
from typing import NamedTuple

import polars as pl

from nvml import dn
from nvml.fexp.interfaces import (
    ExplicitFeatureDataPaths,
    FexpSource,
)
from nvml.flearn.interfaces import FgraphSource
from nvml.qoi.make_flow_data import QOIData
from nvml.xr_helpers import WindDirectionBinNames


class RegData(NamedTuple):
    qoi: pl.DataFrame | None = None
    pcas: pl.DataFrame | None = None
    fexp: pl.DataFrame | None = None

    def provided(self):
        return [(name, df) for name, df in self._asdict().items() if df is not None]

    def joined_on_case(
        self, key: str = dn.case_name, how: str = "inner"
    ) -> pl.DataFrame:
        sources = self.provided()
        if not sources:
            raise ValueError("FeatureSources: nothing to join")
        for name, df in sources:
            if key not in df.columns:
                raise ValueError(f"source {name!r} missing join key {key!r}")

        frames = [df for _, df in sources]
        table = frames[0]
        for df in frames[1:]:
            table = table.join(df, on=key, how=how)
        return table


class QOIxFgraph(NamedTuple):
    fgraph: FgraphSource
    qoi_path: Path
    wind_drn: WindDirectionBinNames

    def reg_data(self) -> pl.DataFrame:
        qdf = QOIData.load(self.qoi_path, self.wind_drn).as_dataframe()
        return RegData(qoi=qdf, pcas=self.fgraph.frame()).joined_on_case()


class QOIxFexp(NamedTuple):
    fexp: FexpSource
    qoi_path: Path

    def reg_data(self, with_categorical: bool = False) -> pl.DataFrame:
        qdf = QOIData.load(self.qoi_path, self.fexp.wind_drn).as_dataframe()
        return RegData(qoi=qdf, fexp=self.fexp.frame(with_categorical)).joined_on_case()


class FexpxFgraph(NamedTuple):
    fgraph: FgraphSource
    fexp_paths: ExplicitFeatureDataPaths  # TODO: why isnt this wrapped up in Fexp?
    wind_drn: WindDirectionBinNames

    def reg_data(self) -> pl.DataFrame:
        edf = FexpSource(self.fexp_paths, self.wind_drn).frame()
        return RegData(pcas=self.fgraph.frame(), fexp=edf).joined_on_case()


class QOIxFeatures(NamedTuple):
    qoi_path: Path
    fgraph: FgraphSource
    fexp: FexpSource

    def reg_data(self, with_categorical: bool = False) -> pl.DataFrame:
        qdf = QOIData.load(self.qoi_path, self.fexp.wind_drn).as_dataframe()
        return RegData(
            qoi=qdf, pcas=self.fgraph.frame(), fexp=self.fexp.frame(with_categorical)
        ).joined_on_case()
