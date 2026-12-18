from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import polars as pl

from nvml import dfc
from nvml.df_names import direction_map
from nvml.xr_helpers import WindDirectionBinNames


class ExplicitFeatureDataPaths(NamedTuple):
    constants: Path
    wind_dep: Path

    @property
    def fc(self):
        return pl.read_parquet(self.constants)

    @property
    def fw(self):
        return pl.read_parquet(self.wind_dep)


@dataclass
class ExplicitFeaturesData:
    df: pl.DataFrame

    @classmethod
    def load(
        cls,
        paths: ExplicitFeatureDataPaths,
        wind_dir: WindDirectionBinNames | None = None,
    ):
        constants_df = pl.read_parquet(paths.constants)
        if not wind_dir:
            return cls(constants_df)

        if wind_dir not in direction_map.keys():
            raise KeyError(
                f"Invalid wind_dir: {wind_dir} not in {direction_map.keys()}"
            )

        long_card_drn = direction_map.get(wind_dir)
        wind_df = pl.read_parquet(paths.wind_dep).filter(
            pl.col(dfc.wind_sector) == long_card_drn
        )
        df = constants_df.join(wind_df, on=dfc.case_name)
        return cls(df)


class FexpSource(NamedTuple):
    paths: ExplicitFeatureDataPaths
    wind_drn: WindDirectionBinNames

    def frame(self) -> pl.DataFrame:
        return ExplicitFeaturesData.load(self.paths, self.wind_drn).df
