from pathlib import Path

_BasePath = type(Path())


class GraphFeatDir(_BasePath):
    @property
    def normalized_areas(self) -> Path:
        return self / "norm_areas.parquet"

    @property
    def normalized_area_labels(self) -> Path:
        return self / "norm_area_labels.parquet"

    @property
    def case_names(self) -> Path:
        return self / "case_names.parquet"

    def gk_graphs_joblib(self, test: bool = True) -> Path:
        if test:
            return self / "test_gk_graphs.joblib"
        return self / "gk_graphs.joblib"

    def kernel_matrices_h5(self, test: bool = True) -> Path:
        if test:
            return self / "test_kernel_matrices.h5"
        return self / "kernel_matrices.h5"

    @property
    def pca_h5(self) -> Path:
        return self / "pca.h5"

    def correlated_pcas(self, kernel: str, label_scheme: str, test: bool = True):
        if test:
            return self / "pca_corr" / f"test_{kernel}_{label_scheme}.parquet"
        return self / "pca_corr" / f"{kernel}_{label_scheme}.parquet"

    @property
    def clusters_h5(self) -> Path:
        return self / "clusters.h5"


class ExplicitFeaturesDir(_BasePath):
    @property
    def const_features(self):
        return self / "const_fea.parquet"

    @property
    def wdep_features(self):
        return self / "wdep_fea.parquet"

    @property
    def spec_stem(self):
        return self / "exp_feat"


class QOIDir(_BasePath):
    @property
    def dataset(self):
        return self / "qoi.nc"

    @property
    def u_crit(self):
        return self / "u_crit.nc"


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

    def reg_result(self, loc: str, name: str):
        p = self / loc / name
        assert p.suffix
        return p

    # def pca_summary(
    #     self,
    #     qoi: str,
    #     kernel: str,
    #     label_scheme: str,
    #     wind_drn: str,
    #     qoi_v: str,
    #     graph_feat_v: str,
    #     feat_type: str,
    # ):
    #     return (
    #         self
    #         / f"{feat_type}_summary"
    #         / f"{qoi}_{kernel}_{label_scheme}_{wind_drn}_qoi{qoi_v}_graph_feat{graph_feat_v}.parquet"
    #     )
    #
    # def fexp_summary(
    #     self, qoi: str, wind_drn: str, qoi_v: str, graph_feat_v: str, feat_type: str
    # ):
    #     return (
    #         self
    #         / f"fexp_{feat_type}_summary"
    #         / f"{qoi}_{wind_drn}_qoi{qoi_v}_graph_feat{graph_feat_v}.parquet"
    #         # TODO: make this based on sha hash
    #     )
    #
    # def fexp_best_model(self, qoi: str, wind_drn: str, qoi_v: str, graph_feat_v: str):
    #     return (
    #         self
    #         / "fexp_best_model"
    #         / f"{qoi}_{wind_drn}_qoi{qoi_v}_graph_feat{graph_feat_v}.json"
    #     )
    #
    # def fexp_best_model_coeffs(
    #     self, qoi: str, wind_drn: str, qoi_v: str, graph_feat_v: str
    # ):
    #     return (
    #         self
    #         / "fexp_best_model_coeffs"
    #         / f"{qoi}_{wind_drn}_qoi{qoi_v}_graph_feat{graph_feat_v}.csv"
    #     )
