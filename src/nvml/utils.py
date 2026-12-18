# inject profile once and share this to tother modules..

from typing import NamedTuple

from utils4plots.save import ProfileName

from nvml.xr_helpers import WindDirectionBinNames


class Physics(NamedTuple):
    rho = 1.225  # kg/m3  # TODO: verify from energyplus
    g = 9.8  # m/s2  # TODO..
    pass


class ActiveSettings(NamedTuple):
    profile: ProfileName
    random_state: int
    wind_speed_cutoff: float
    wind_drn: WindDirectionBinNames
    n_clusters: list[int]
    percentage_of_variance_explained: int
    explicit_feature_max_corr: float

    room_height: float
    window_height: float
    door_height: float
    Ri_threshold: float


# TODO: should actually be config setting that goes with the eplus data loc, currently, read from msd/ep2/interfaces::make_details
room_height = 3  # m
window_height = room_height * 0.5
door_height = room_height * 0.7

das = ActiveSettings(
    "slides",
    12345,
    1,
    "N",
    [2, 3, 4, 5],
    80,
    0.6,
    room_height,
    window_height,
    door_height,
    0.1,
)
