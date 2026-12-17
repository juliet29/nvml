from pathlib import Path
from typing import NamedTuple

import polars as pl

from nvml import dn
from nvml.fexp.data.interfaces import ExplicitFeatureDataPaths, ExplicitFeaturesData
from nvml.flearn.interfaces import KernelId, PCAData
from nvml.qoi.make_flow_data import QOIData
from nvml.xr_helpers import WindDirectionBinNames


class RegData(NamedTuple):
    qoi: pl.DataFrame | None = None
    pcas: pl.DataFrame | None = None
    explicit: pl.DataFrame | None = None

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
    qoi_path: Path
    pca_path: Path
    cases_path: Path
    kernel_id: KernelId
    wind_drn: WindDirectionBinNames


def get_qoi_fgraph(ps: QOIxFgraph):
    pdf = PCAData.load(ps.pca_path, ps.kernel_id).as_dataframe(ps.cases_path)
    qdf = QOIData.load(ps.qoi_path, ps.wind_drn).as_dataframe()
    rdf = RegData(qoi=qdf, pcas=pdf).joined_on_case()
    return rdf


class FexpxFgraph(NamedTuple):
    fexp_paths: ExplicitFeatureDataPaths
    pca_path: Path
    cases_path: Path
    kernel_id: KernelId
    wind_drn: WindDirectionBinNames


def get_fexp_fgraph(ps: FexpxFgraph):
    pdf = PCAData.load(ps.pca_path, ps.kernel_id).as_dataframe(ps.cases_path)
    edf = ExplicitFeaturesData.load(ps.fexp_paths, ps.wind_drn).df
    rdf = RegData(pcas=pdf, explicit=edf).joined_on_case()
    return rdf
