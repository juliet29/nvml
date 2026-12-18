from typing import Generic, TypeVar

from p2._settings import settings
from p2.paths.file_names import ExplicitFeaturesDir, GraphFeatDir, QOIDir, RegModelDir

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
    v2 = QOIDir(base / "v2")


class ExplictFeatures(LookUpTable[ExplicitFeaturesDir]):
    base = settings.path_to_data / "exp_feat"
    v1 = ExplicitFeaturesDir(base / "v1")
    v2 = ExplicitFeaturesDir(base / "v2")
    # v4 = ExplicitFeaturesDir(base / "v4")
    # v5 = ExplicitFeaturesDir(base / "v5")


class GraphFeatures(LookUpTable[GraphFeatDir]):
    base = settings.path_to_data / "graph_feat"
    v1 = GraphFeatDir(base / "v1")
    v2 = GraphFeatDir(base / "v2")
    v3 = GraphFeatDir(base / "v3")


class RegressionModels(LookUpTable[RegModelDir]):
    base = settings.path_to_data / "reg"
    v1 = RegModelDir(base / "v1")
    v2 = RegModelDir(base / "v2")


class Temp:
    base = settings.path_to_data / "temp_data"


class DataPaths:
    qois = QOIs
    exp_feat = ExplictFeatures
    graph_feat = GraphFeatures
    reg = RegressionModels
    temp = Temp
