from typing import Generic, TypeVar

from p2._settings import settings
from p2.paths.file_names import ExplicitFeaturesDir, GraphRepDir, QOIDir, RegModelDir

T = TypeVar("T")


class LookUpTable(Generic[T]):
    def __getitem__(self, key: str) -> T:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc


class QOIs(LookUpTable[QOIDir]):
    base = settings.path_to_data / "qoi"
    v1 = QOIDir(base / "v1")


class ExplictFeatures(LookUpTable[ExplicitFeaturesDir]):
    base = settings.path_to_data / "exp_feat"
    aug20 = base / "aug20"
    aug20v2 = ExplicitFeaturesDir(base / "aug20v2")
    v3 = ExplicitFeaturesDir(base / "v3")
    v4 = ExplicitFeaturesDir(base / "v4")
    v5 = ExplicitFeaturesDir(base / "v5")


class GraphFeatures(LookUpTable[GraphRepDir]):
    base = settings.path_to_data / "graph_feat"
    v1 = GraphRepDir(base / "v1")
    v2 = GraphRepDir(base / "v2")


class RegressionModels(LookUpTable[RegModelDir]):
    base = settings.path_to_data / "reg"
    v1 = RegModelDir(base / "v1")


class Temp:
    base = settings.path_to_data / "temp_data"


class DataPaths:
    qois = QOIs
    exp_feat = ExplictFeatures
    graph_feat = GraphFeatures
    reg = RegressionModels
    temp = Temp
