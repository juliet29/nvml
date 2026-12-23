from dataclasses import dataclass
from enum import StrEnum, auto
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import polars as pl
from utils4plots import FigureProducer, ProfileName, save_figure_set

from nvml.cases.case_config import MakeConfig
from nvml.flearn.interfaces import KernelId
from nvml.rprep.reg_sources import QOIxFeatures, QOIxFexp
from nvml.rrun.viz.tabulate_fexp_indoor_plans import tabulate_progression_plans
from nvml.rrun.viz.tabulate_indoor_categories import tabulate_indoor_categories
from nvml.rrun.viz.tabulate_pca_eval import tabulate_pca_eval
from nvml.rrun.viz.tabulate_qoi_models import tabulate_qoi_models
from nvml.rrun.viz.viz_fexp_coeffs import plot_fexp_coeffs
from nvml.rrun.viz.viz_fexp_indoor import plot_indoor_odds
from nvml.rrun.viz.viz_fexp_indoor_plans import plot_progression_plans
from nvml.rrun.viz.viz_fexp_parsimony import plot_top_parsimony
from nvml.rrun.viz.viz_pca_eval import plot_pca_eval, plot_pca_eval_compare


class RrunArtifacts(StrEnum):
    parsimony = auto()
    fexp_coeffs = auto()
    indoor_odds = auto()
    indoor_plans = auto()
    indoor_plans_table = auto()
    pca_eval = auto()
    pca_eval_table = auto()
    indoor_categories = auto()
    qoi_models = auto()


@dataclass
class DataItem:
    path: Path

    @cached_property
    def df(self) -> pl.DataFrame:
        return pl.read_parquet(self.path)


class PcaCell(NamedTuple):
    kid: KernelId
    summary: DataItem
    src: QOIxFeatures


class RrunData(NamedTuple):
    fexp_powerset: DataItem
    fexp_coeffs_S: DataItem
    fexp_coeffs_E: DataItem
    indoor_coeffs: DataItem


@dataclass
class RrunArtifactSet:
    output_path: Path
    data: RrunData
    profile: ProfileName
    cfg: MakeConfig
    wind_drn: str
    src: QOIxFexp
    pca_cells: list[PcaCell]
    random_state: int
    indoor_intake_threshold: float

    @cached_property
    def progression_df(self) -> pl.DataFrame:
        return self.src.reg_data(with_categorical=True)

    @cached_property
    def pca_cell_data(self) -> list[tuple[KernelId, pl.DataFrame, pl.DataFrame]]:
        return [(c.kid, c.summary.df, c.src.reg_data()) for c in self.pca_cells]

    def parsimony(self):
        with plt.rc_context({"figure.figsize": (15, 8.5)}):
            return plot_top_parsimony(self.data.fexp_powerset.df)

    def fexp_coeffs(self):
        d = self.data
        labels = ["N_SOUTH_orr", "ALL_SOUTH_orr", "ALL_EAST_orr"]
        with plt.rc_context({"figure.figsize": (8.5, 12)}):
            f1 = plot_fexp_coeffs(d.fexp_coeffs_S.df, wind_drn="N")
            f2 = plot_fexp_coeffs(d.fexp_coeffs_S.df, wind_drn="ALL")
            f3 = plot_fexp_coeffs(d.fexp_coeffs_E.df, wind_drn="ALL")
        return ([f1, f2, f3], labels)

    def indoor_odds(self):
        df = self.data.indoor_coeffs.df
        f1 = plot_indoor_odds(df, "OLD")
        f2 = plot_indoor_odds(df, "UPDATED")
        return ([f1, f2], ["old", "updated"])

    def indoor_plans(self):
        return plot_progression_plans(self.cfg, self.progression_df, self.wind_drn)

    def indoor_plans_table(self):
        return tabulate_progression_plans(self.progression_df)

    def pca_eval(self):
        primary = self.pca_cells[0]
        with plt.rc_context({"figure.figsize": (10, 6)}):
            single = plot_pca_eval(
                primary.summary.df, primary.src.reg_data(), self.random_state
            )
            compare = plot_pca_eval_compare(self.pca_cell_data, self.random_state)
        return ([single, compare], ["og", "compare"])

    def pca_eval_table(self):
        return tabulate_pca_eval(self.pca_cell_data)

    def indoor_categories(self):
        return tabulate_indoor_categories(
            self.progression_df, self.indoor_intake_threshold, self.random_state
        )

    def qoi_models(self):
        return tabulate_qoi_models(
            self.progression_df, self.indoor_intake_threshold, self.random_state
        )

    def generate(self, only: frozenset[RrunArtifacts] = frozenset()):
        artifacts_to_produce: dict[RrunArtifacts, FigureProducer] = {
            RrunArtifacts.parsimony: self.parsimony,
            RrunArtifacts.fexp_coeffs: self.fexp_coeffs,
            RrunArtifacts.indoor_odds: self.indoor_odds,
            RrunArtifacts.indoor_plans: self.indoor_plans,
            RrunArtifacts.indoor_plans_table: self.indoor_plans_table,
            RrunArtifacts.pca_eval: self.pca_eval,
            RrunArtifacts.pca_eval_table: self.pca_eval_table,
            RrunArtifacts.indoor_categories: self.indoor_categories,
            RrunArtifacts.qoi_models: self.qoi_models,
        }
        return save_figure_set(
            artifacts_to_produce, self.output_path, self.profile, only
        )
