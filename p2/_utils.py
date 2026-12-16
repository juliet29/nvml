import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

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


def make_summary_name(
    feat_type: str, ap: ActivePaths, kid: KernelId, wind_dir: WindDirectionBinNames
):
    qoi_v, feat_v = ap.qois_selection, ap.graph_feat_selection
    return ap.regressions.summaries(
        kid.kernel, kid.scheme, wind_dir, qoi_v, feat_v, feat_type
    )


# here is a place where git hash will be useful..
