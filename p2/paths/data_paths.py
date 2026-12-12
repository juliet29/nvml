from typing import Generic, TypeVar

from p2.paths.file_names import GraphRepDir, RegModelRunDir, RegressionDir
from p2.settings import settings

T = TypeVar("T")


class LookUpTable(Generic[T]):
    def __getitem__(self, key: str) -> T:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc


class RegressionModels(LookUpTable[RegModelRunDir]):
    base = settings.path_to_data / "reg"
    aug20 = base / "aug20"
    aug20v2 = RegressionDir(base / "aug20v2")
    v3 = RegressionDir(base / "v3")
    v4 = RegressionDir(base / "v4")
    v5 = RegressionDir(base / "v5")
    run_v1 = RegModelRunDir(base / "run_v1")


class GraphKernels(LookUpTable[GraphRepDir]):
    base = settings.path_to_data / "kern"
    v1 = GraphRepDir(base / "v1")
    v2 = GraphRepDir(base / "v2")


class Temp:
    base = settings.path_to_data / "temp_data"


class DataPaths:
    reg = RegressionModels
    kern = GraphKernels
    temp = Temp
