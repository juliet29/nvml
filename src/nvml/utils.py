# inject profile once and share this to tother modules..

from typing import NamedTuple

from utils4plots.save import ProfileName

from nvml.xr_helpers import WindDirectionBinNames


class ActiveSettings(NamedTuple):
    profile: ProfileName
    random_state: int
    wind_speed_cutoff: float
    wind_drn: WindDirectionBinNames
    n_clusters: list[int]
    percentage_of_variance_explained: int
    explicit_feature_max_corr: float


das = ActiveSettings("slides", 12345, 1, "N", [2, 3, 4, 5], 80, 0.6)
