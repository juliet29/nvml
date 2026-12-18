from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import polars as pl
from utils4plots import FigureProducer, ProfileName, save_figure_set

from nvml import das
from nvml.rrun.viz.viz_fexp_parsimony import plot_top_parsimony


class RrunArtifacts(StrEnum):
    parsimony = "parsimony"
    pass


class Data(NamedTuple):
    fexp_powerset: pl.DataFrame


@dataclass
class RrunArtifactSet:
    output_path: Path
    fexp_parsimony_path: Path
    # wind_drn: WindDirectionBinNames = das.wind_drn
    profile: ProfileName = das.profile

    @cached_property
    def data(self):
        return Data(fexp_powerset=pl.read_parquet(self.fexp_parsimony_path))

    def parsimony(self):

        with plt.rc_context({"figure.figsize": (15, 8.5)}):
            return plot_top_parsimony(self.data.fexp_powerset)

    def generate(self, only: frozenset[RrunArtifacts] = frozenset()):
        artifacts_to_produce: dict[RrunArtifacts, FigureProducer] = {
            RrunArtifacts.parsimony: self.parsimony
        }
        return save_figure_set(
            artifacts_to_produce, self.output_path, self.profile, only
        )
