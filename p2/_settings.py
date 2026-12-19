from pathlib import Path
from typing import Literal

import pyprojroot
from plyze.qoi.xarray_helpers import CardinalNameLiteral
from pydantic import DirectoryPath, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict, YamlConfigSettingsSource

from nvml.artifact_utils.provenance import SettingsProvenance

BASE_DIR = pyprojroot.find_root(pyprojroot.has_dir(".git"))


class Settings(BaseSettings):
    # machine-specific paths
    artifacts: DirectoryPath
    msd_eplus_v1: DirectoryPath
    msd_eplus_v2: DirectoryPath
    case_names_file: str

    # -- iteration-specific paths, from config.yaml ---
    # flow graph selection
    eplus_version: str
    scale: str
    orientation: CardinalNameLiteral
    qois_selection: str
    # `epochs` -> distinct change in generation approach
    exp_feat_selection: str
    graph_feat_selection: str
    regression_selection: str

    # -- provenance -> detailed settings that control outputs ---
    provenance: SettingsProvenance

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
    def path_to_data(self) -> Path:
        return self.artifacts / "data"

    @computed_field
    @property
    def path_to_results(self) -> Path:
        return self.artifacts / "results"

    @computed_field
    @property
    def path_to_temp(self) -> Path:
        return self.artifacts / "temp"


settings = Settings()  # pyright: ignore[reportCallIssue]
