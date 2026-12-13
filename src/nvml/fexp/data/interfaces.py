from pathlib import Path
from typing import NamedTuple

import polars as pl


class RegDataPaths(NamedTuple):
    constants: Path
    wind_dep: Path

    @property
    def fc(self):
        return pl.read_parquet(self.constants)

    @property
    def fw(self):
        return pl.read_parquet(self.wind_dep)
