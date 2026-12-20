import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from nvml.constants import QOINames
from nvml.fexp.interfaces import ExplicitFeatureDataPaths
from nvml.flearn.interfaces import KernelId
from nvml.xr_helpers import WindDirectionBinNames
from p2.paths.active_paths import ActivePaths


def show_or_save(fig: Figure, save: bool, name: str):
    matplotlib.use("module://matplotlib-backend-kitty")
    if save:
        pass  # TODO: save to temp, maybe with random name?

    else:
        plt.show()

    pass


def make_fexp_paths(ap: ActivePaths):
    ep = ap.exp_feat_paths
    return ExplicitFeatureDataPaths(ep.const_features, ep.wdep_features)


# TODO: delete from here down
def make_best_model_name(
    qoi: QOINames, ap: ActivePaths, wind_drn: WindDirectionBinNames
):
    qoi_v, feat_v = ap.qois_selection, ap.graph_feat_selection
    return ap.regression_paths.fexp_best_model(qoi, wind_drn, qoi_v, feat_v)


def make_best_model_coeffs_name(
    qoi: QOINames, ap: ActivePaths, wind_drn: WindDirectionBinNames
):
    qoi_v, feat_v = ap.qois_selection, ap.graph_feat_selection
    return ap.regression_paths.fexp_best_model_coeffs(qoi, wind_drn, qoi_v, feat_v)


def make_summary_name(
    qoi: QOINames,
    feat_type: str,
    ap: ActivePaths,
    wind_drn: WindDirectionBinNames,
    kid: KernelId | None = None,
):
    qoi_v, feat_v = ap.qois_selection, ap.graph_feat_selection
    if "pca" in feat_type:
        assert kid
        return ap.regression_paths.pca_summary(
            qoi, kid.kernel, kid.scheme, wind_drn, qoi_v, feat_v, feat_type
        )

    elif "fexp" in feat_type:
        return ap.regression_paths.fexp_summary(qoi, wind_drn, qoi_v, feat_v, feat_type)

    raise ValueError(f"Unknown feat_type: {feat_type}")


# here is a place where git hash will be useful..
#
