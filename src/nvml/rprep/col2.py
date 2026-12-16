from typing import NamedTuple

import polars as pl

from nvml import dn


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
