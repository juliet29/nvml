from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import TypeVar

from p2.paths.file_names import ExplicitFeaturesDir, GraphFeatDir, QOIDir, RegModelDir
from p2.paths.selections import ExpFeatVersion, GraphFeatVersion, QoiVersion, RegVersion

T = TypeVar("T")


def versioned(dir_cls: Callable[[Path], T], base: Path, versions: type[Enum]) -> dict[str, T]:
    return {v.name: dir_cls(base / v.name) for v in versions}


class DataPaths:
    def __init__(self, root: Path):
        self.root = root

    @property
    def qois(self) -> dict[str, QOIDir]:
        return versioned(QOIDir, self.root / "qoi", QoiVersion)

    @property
    def exp_feat(self) -> dict[str, ExplicitFeaturesDir]:
        return versioned(ExplicitFeaturesDir, self.root / "exp_feat", ExpFeatVersion)

    @property
    def graph_feat(self) -> dict[str, GraphFeatDir]:
        return versioned(GraphFeatDir, self.root / "graph_feat", GraphFeatVersion)

    @property
    def reg(self) -> dict[str, RegModelDir]:
        return versioned(RegModelDir, self.root / "reg", RegVersion)

    @property
    def temp(self) -> Path:
        return self.root / "temp_data"
