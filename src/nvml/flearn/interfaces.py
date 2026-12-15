from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Generic, Iterable, Literal, Self, TypeVar

import h5py
import numpy as np
from numpy.typing import NDArray

LabelSchemeNames = Literal["null", "int_ext", "normal_area_ratio"]
# KernelNames = Literal["wl", "sp", "sm"]
KernelNames = Literal["wl", "sm"]


@dataclass
class KernelId:
    kernel: KernelNames
    scheme: LabelSchemeNames

    def get_name(self) -> str:
        return f"{self.kernel}/{self.scheme}"

    @property
    def as_tuple(self):
        return (self.kernel, self.scheme)

    @property
    def path_name(self):
        return f"{self.kernel}_{self.scheme}"


@dataclass
class ClusterId(KernelId):
    k: int

    def get_name(self) -> str:
        return f"{self.kernel}/{self.scheme}/{self.k}"


# TODO: these might reasonably live in a utils
def read_h5_array(path: Path, key: str) -> NDArray:
    with h5py.File(path, "r") as f:
        return np.array(f[key])


IdT = TypeVar("IdT", bound=KernelId)


@dataclass
class H5GroupData(Generic[IdT]):
    id: IdT
    FIELDS: ClassVar[tuple[str, ...]]

    def save(self, f: h5py.File):
        for name in self.FIELDS:
            f.create_dataset(
                f"{self.id.get_name()}/{name}",
                data=getattr(self, name),
                compression="gzip",
            )

    @classmethod
    def load(cls, path: Path, id: IdT) -> Self:
        key = id.get_name()
        arrays = {name: read_h5_array(path, f"{key}/{name}") for name in cls.FIELDS}
        return cls(id, **arrays)


@dataclass
class KernelData(H5GroupData[KernelId]):
    matrix: NDArray
    FIELDS: ClassVar[tuple[str, ...]] = ("matrix",)


@dataclass
class PCAData(H5GroupData[KernelId]):
    components: NDArray
    eigenvalues: NDArray
    FIELDS: ClassVar[tuple[str, ...]] = ("components", "eigenvalues")


@dataclass
class ClusterData(H5GroupData[ClusterId]):
    labels: NDArray
    coeffs: NDArray
    FIELDS: ClassVar[tuple[str, ...]] = ("labels", "coeffs")


def save_group_datasets(out_path: Path, items: Iterable[H5GroupData]):
    with h5py.File(out_path, "w") as f:
        for data in items:
            data.save(f)
