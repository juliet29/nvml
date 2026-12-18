import matplotlib
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from loguru import logger
from matplotlib.figure import Figure
from tqdm import tqdm
from utils4plans.lists import unnest

from nvml.constants import QOINames
from nvml.fexp.data.interfaces import ExplicitFeatureDataPaths
from nvml.flearn.interfaces import KernelId
from nvml.io import read_graph_from_cfg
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
    qoi: QOINames,
    feat_type: str,
    ap: ActivePaths,
    wind_dir: WindDirectionBinNames,
    kid: KernelId | None = None,
):
    qoi_v, feat_v = ap.qois_selection, ap.graph_feat_selection
    if "pca" in feat_type:
        assert kid
        return ap.regressions.pca_summary(
            qoi, kid.kernel, kid.scheme, wind_dir, qoi_v, feat_v, feat_type
        )

    elif "fexp" in feat_type:
        return ap.regressions.fexp_summary(qoi, wind_dir, qoi_v, feat_v, feat_type)


def make_fexp_paths(ap: ActivePaths):
    ep = ap.exp_feat
    return ExplicitFeatureDataPaths(ep.const_features, ep.wdep_features)


# here is a place where git hash will be useful..
#


def load_graphs_parallel(
    acp,
    n_cases: int = 20,
    n_jobs: int | None = 15,
    prefer: str | None = None,
):
    logger.info("Loading graphs")

    def _load_one(i: int):
        return acp.graph_cfg.get_one_case(i), read_graph_from_cfg(acp.graph_cfg, ix=i)

    tasks = (delayed(_load_one)(i) for i in range(n_cases))
    results_gen = Parallel(
        n_jobs=n_jobs,
        prefer=prefer,
        return_as="generator_unordered",
        batch_size="auto",
    )(tasks)

    res = [item for item in tqdm(results_gen, total=n_cases) if item[1]]
    case_names, graphs = unnest(res)
    return case_names, graphs
