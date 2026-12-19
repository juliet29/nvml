from pathlib import Path
from typing import Literal

import pyprojroot
from pydantic import DirectoryPath, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict, YamlConfigSettingsSource

from nvml.artifact_utils.provenance import SettingsProvenance

BASE_DIR = pyprojroot.find_root(pyprojroot.has_dir(".git"))

sp = SettingsProvenance()  # if possible, also read from the yaml? or is computed field


class Settings(BaseSettings):
    # machine-specific paths
    artifacts: DirectoryPath
    msd_eplus_v1: DirectoryPath
    msd_eplus_v2: DirectoryPath
    case_names_file: str

    # -- iteration-specific paths, from config.yaml ---
    graph_cfg_selection: str
    qois_selection: str
    exp_feat_selection: str
    graph_feat_selection: str
    regression_selection: str

    # -- provenance ---
    provenance: SettingsProvenance  # = sp

    # random_state: int
    # wind_speed_cutoff: float

    # settings config -----
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        yaml_file=BASE_DIR / "config.yaml",
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        return (
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls),
        )

    # ------ figures ------
    figure_profile: Literal["journal", "slides"] = (
        "slides"  # TODO: add this to yaml.. # TODO: how to broadcast this.. to all_figs.py efficiently
    )

    @computed_field
    @property
    def path_to_figures(self) -> Path:
        return self.artifacts / "figures" / self.figure_profile

    @computed_field
    @property
    def path_to_temp(self) -> Path:
        return self.artifacts / "temp"

    @computed_field
    @property
    def path_to_data(self) -> Path:
        return self.artifacts / "data"

    @computed_field
    @property
    def path_to_results(self) -> Path:
        return self.artifacts / "results"

    # @computed_field
    # @property
    # def figure_ext(self) -> str:
    #     return "pdf" if self.figure_profile == "journal" else "svg"
    #
    # def fig_path(self, *parts: str | Path) -> Path:
    #     return self.path_to_figures.joinpath(*parts).with_suffix(f".{self.figure_ext}")
    #
    # def results_path(self, *parts: str | Path, ext: str) -> Path:
    #     return self.path_to_results.joinpath(*parts).with_suffix(f".{ext}")
    #
    # @computed_field
    # @property
    # def path_to_figure_data(self) -> Path:
    #     return self.artifacts / "figure_data"
    #
    # def fig_data_path(self, *parts: str | Path, ext: str) -> Path:
    #     return self.path_to_figure_data.joinpath(*parts).with_suffix(f".{ext}")
    #
    # ------ other artifacts ----------
    # --- config for accessing graphs..


settings = Settings()  # pyright: ignore[reportCallIssue]
