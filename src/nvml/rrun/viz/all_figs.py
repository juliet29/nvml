from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import polars as pl
from utils4plots import FigureProducer, ProfileName, save_figure_set

from nvml import das
from nvml.rrun.viz.viz_fexp_coeffs import plot_fexp_coeffs
from nvml.rrun.viz.viz_fexp_parsimony import plot_top_parsimony


class RrunArtifacts(StrEnum):
    parsimony = "parsimony"
    # fexp_coeffs_N = "fexp_coeffs_N"  # for now, just north / will add another axis for all, and east later..
    fexp_coeffs = "fexp_coeffs"  # for now, just north / will add another axis for all, and east later..


class Data(NamedTuple):
    fexp_powerset: pl.DataFrame
    fexp_coeffs_S: pl.DataFrame
    fexp_coeffs_E: pl.DataFrame
    # best_model: BestModel


@dataclass
class RrunArtifactSet:
    output_path: Path
    fexp_parsimony_path: Path
    fexp_coeff_path_S: Path
    fexp_coeff_path_E: Path
    # fexp_best_model_path: Path
    # wind_drn: WindDirectionBinNames = das.wind_drn)
    profile: ProfileName = das.profile

    @cached_property
    def data(self):
        return Data(
            fexp_powerset=pl.read_parquet(self.fexp_parsimony_path),
            fexp_coeffs_S=pl.read_parquet(self.fexp_coeff_path_S),
            fexp_coeffs_E=pl.read_parquet(self.fexp_coeff_path_E),
            # best_model=BestModel.load(self.fexp_best_model_path),
        )

    def parsimony(self):
        with plt.rc_context({"figure.figsize": (15, 8.5)}):
            return plot_top_parsimony(self.data.fexp_powerset)

    # def fexp_coeffs(self):
    #     with plt.rc_context({"figure.figsize": (8.5, 12)}):
    #         return plot_fexp_coeffs(self.data.fexp_coeffs_E, wind_drn="N")
    #
    def fexp_coeffs(self):
        labels = ["N_SOUTH_orr", "ALL_SOUTH_orr", "ALL_EAST_orr"]
        # names = [f"{RrunArtifacts.fexp_coeffs}_{i}" for i in labels]
        with plt.rc_context({"figure.figsize": (8.5, 12)}):
            f1 = plot_fexp_coeffs(self.data.fexp_coeffs_S, wind_drn="N")
            f2 = plot_fexp_coeffs(self.data.fexp_coeffs_S, wind_drn="ALL")
            f3 = plot_fexp_coeffs(self.data.fexp_coeffs_E, wind_drn="ALL")
        return ([f1, f2, f3], labels)

    def generate(self, only: frozenset[RrunArtifacts] = frozenset()):
        artifacts_to_produce: dict[RrunArtifacts, FigureProducer] = {
            RrunArtifacts.parsimony: self.parsimony,
            RrunArtifacts.fexp_coeffs: self.fexp_coeffs,
        }
        return save_figure_set(
            artifacts_to_produce, self.output_path, self.profile, only
        )
