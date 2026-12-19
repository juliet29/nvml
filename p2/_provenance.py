from nvml.artifact_utils.provenance import QoiSpec, RegimeFilterSpec
from p2._settings import settings

pr = settings.provenance


def qoi_spec(self) -> QoiSpec:
    regime = (
        # TODO: dont want this to live directly on settings, ideally can be defined by src
        RegimeFilterSpec(pr.Ri_threshold, pr.u_crit_quantile)
        if self.qoi_filtered
        else None  # driven by the epoch/config, not a src default
    )
    return QoiSpec(
        self.flow_graphs_spec,
        self.qois_selection,
        pr.wind_speed_cutoff,
        regime_filter=regime,
    )
