from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from p2.paths.file_names import ExplicitFeaturesDir, GraphFeatDir, QOIDir, RegModelDir

T = TypeVar("T")


def versioned(dir_cls: Callable[[Path], T], base: Path, versions: list[str]) -> dict[str, T]:
    return {version: dir_cls(base / version) for version in versions}


class DataPaths:
    def __init__(self, root: Path):
        self.root = root

    @property
    def qois(self) -> dict[str, QOIDir]:
        return versioned(QOIDir, self.root / "qoi", ["v1", "v2"])

    @property
    def exp_feat(self) -> dict[str, ExplicitFeaturesDir]:
        return versioned(ExplicitFeaturesDir, self.root / "exp_feat", ["v1", "v2"])

    @property
    def graph_feat(self) -> dict[str, GraphFeatDir]:
        return versioned(GraphFeatDir, self.root / "graph_feat", ["v1", "v2", "v3"])

    @property
    def reg(self) -> dict[str, RegModelDir]:
        return versioned(RegModelDir, self.root / "reg", ["v1", "v2"])

    @property
    def temp(self) -> Path:
        return self.root / "temp_data"
