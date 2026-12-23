import shutil
from enum import Enum

from cyclopts import App
from loguru import logger

from p2._active_study import active_study as acy
from p2._settings import settings
from p2.paths.out_paths import FigurePaths
from p2.paths.selections import (
    PRESETS,
    ExpFeatVersion,
    GraphFeatVersion,
    Preset,
    QoiVersion,
    RegVersion,
)

study_app = App(name="study", help="Study-level config: selection + preset catalogs")


@study_app.command()
def clean_figs():
    figure_dirs = [
        settings.path_to_figures / FigurePaths.qoi,
        settings.path_to_figures / FigurePaths.fexp,
        settings.path_to_figures / FigurePaths.rrun,
    ]

    def remove(directory):
        if directory.exists():
            shutil.rmtree(directory)
            logger.info(f"Removed {directory}")

    for directory in figure_dirs:
        remove(directory)


@study_app.command()
def list_selections():
    catalog = [
        ("qoi", QoiVersion, acy.qois_selection),
        ("exp_feat", ExpFeatVersion, acy.exp_feat_selection),
        ("graph_feat", GraphFeatVersion, acy.graph_feat_selection),
        ("reg", RegVersion, acy.regression_selection),
    ]

    def show(label: str, versions: type[Enum], active: str):
        logger.info(f"{label} (active: {active})")
        for v in versions:
            marker = "→" if v.name == active else " "
            logger.info(f"  {marker} {v.name}: {v.value}")

    for label, versions, active in catalog:
        show(label, versions, active)


@study_app.command()
def list_presets():
    active = settings.preset

    def show(preset: Preset):
        marker = "→" if preset.name == active else " "
        logger.info(f"{marker} {preset.name}: {preset.note}")
        logger.info(
            f"    qoi={preset.qoi.name}  exp_feat={preset.exp_feat.name}  "
            f"graph_feat={preset.graph_feat.name}  reg={preset.reg.name}"
        )

    for preset in PRESETS.values():
        show(preset)
