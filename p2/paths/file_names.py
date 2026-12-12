from pathlib import Path

_BasePath = type(Path())


class GraphRepDir(_BasePath):
    def gk_graphs_joblib(self, test: bool = True) -> Path:
        if test:
            return self / "test_gk_graphs.joblib"
        return self / "gk_graphs.joblib"

    @property
    def kernel_matrices_h5(self) -> Path:
        return self / "kernel_matrices.h5"

    @property
    def clusters_h5(self) -> Path:
        return self / "clusters.h5"

    @property
    def pca_h5(self) -> Path:
        return self / "pca.h5"


class ExplicitFeaturesDir(_BasePath):
    @property
    def const_features(self):
        return self / "const_fea.parquet"

    @property
    def wdep_features(self):
        return self / "wdep_fea.parquet"


class QOIDir(_BasePath):
    @property
    def dataset(self):
        return self / "qoi.nc"


class RegModelDir(_BasePath):
    @property
    def metrics(self) -> Path:
        return self / "model_comparison.csv"

    @property
    def coefficients(self) -> Path:
        return self / "all_coefficients.csv"

    @property
    def data_spec(self) -> Path:
        return self / "data_spec.json"
