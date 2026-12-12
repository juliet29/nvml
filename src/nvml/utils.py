# inject profile once and share this to tother modules..

from typing import NamedTuple

from utils4plots.save import ProfileName


class ActiveSettings(NamedTuple):
    profile: ProfileName
    random_state: int
    wind_speed_cutoff: float


das = ActiveSettings("slides", 12345, 1)
