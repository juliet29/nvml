from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

from numpy.typing import NDArray

from nvml.io import read_h5_array

# TODO: naming, and data access.. for graphs, kernel, pca, cluster
LabelSchemeNames = Literal["null", "int_ext", "area_ratio", "discrete_area_ratio"]
KernelNames = Literal["wl", "sp", "sm"]


@dataclass
class PCAId:
    kernel: KernelNames
    scheme: LabelSchemeNames

    def get_name(self) -> str:
        return f"{self.kernel}/{self.scheme}"

    @property
    def as_tuple(self):
        return (self.kernel, self.scheme)

    @property
    def path_name(self):
        cname = f"{self.kernel}_{self.scheme}"
        return cname


@dataclass
class ClusterId(PCAId):
    k: int

    def get_name(self) -> str:
        return f"{self.kernel}/{self.scheme}/{self.k}"


class PCANames:
    components = "components"
    eigenvalues = "eigenvalues"

    def as_list(self, name):
        comps, eigs = tuple(f"{name}/{i}" for i in [self.components, self.eigenvalues])
        return comps, eigs


@dataclass
class PCAData:
    id: PCAId
    components: NDArray
    eigenvalues: NDArray

    @classmethod
    def load(cls, path: Path, id: PCAId):
        comps, eigs = PCANames().as_list(id.get_name())
        return cls(id, read_h5_array(path, comps), read_h5_array(path, eigs))


@dataclass
class ClusterData(NamedTuple):
    id: ClusterId
    labels: NDArray
    coeffs: NDArray

    @classmethod
    def load(cls, path: Path, id: ClusterId):
        dataset = read_h5_array(path, id.get_name())
        # TODO: issues is that these are read differntly...
        return cls(id, labels=dataset[0], coeffs=dataset[1])
