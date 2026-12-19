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
        wind_drn: WindDirectionBinNames | None = None,
    ):
        constants_df = pl.read_parquet(paths.constants)
        if not wind_drn:
            return cls(constants_df)

        if wind_drn not in direction_map.keys():
            raise KeyError(
                f"Invalid wind_drn: {wind_drn} not in {direction_map.keys()}"
            )

        long_card_drn = direction_map.get(wind_drn)
        wind_df = pl.read_parquet(paths.wind_dep).filter(
            pl.col(dfc.wind_sector) == long_card_drn
        )
        df = constants_df.join(wind_df, on=dfc.case_name)
        return cls(df)


feature_caps = {dfc.max_degree: 6}


# def categorize_max_degree(
#     df: pl.DataFrame, features: list[str], cap: int = 6
# ) -> tuple[pl.DataFrame, list[str]]:
#     if dfc.max_degree not in features:
#         return df, features
#     capped_df =
#     return capped_df, replace_capped_features(features)


class FexpSource(NamedTuple):
    paths: ExplicitFeatureDataPaths
    wind_drn: WindDirectionBinNames

    def frame(self, with_categorical: bool = False) -> pl.DataFrame:
        df = ExplicitFeaturesData.load(self.paths, self.wind_drn).df
        if with_categorical:
            return df.with_columns(
                pl.col(dfc.max_degree)
                .clip(upper_bound=feature_caps[dfc.max_degree])
                .cast(pl.Int64)
                .alias(dfc.max_degree_capped)
            )
        return df
