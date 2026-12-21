from enum import Enum, unique
from typing import NamedTuple


@unique
class QoiVersion(Enum):
    v1 = "unfiltered"
    v2 = "u_crit pressure-regime filtered"


@unique
class ExpFeatVersion(Enum):
    v1 = "against unfiltered regime"
    v2 = "wind-dependent features regenerated against the u_crit-filtered regime"


@unique
class GraphFeatVersion(Enum):
    # TODO: figure this out..
    v1 = "initial tests"
    v2 = "add normalized area labels"
    v3 = "aligning pcas with qois, drop clusters"


@unique
class RegVersion(Enum):
    v1 = "against unfiltered regime"
    v2 = "generated qois against u_crit-filtered regime"


class Preset(NamedTuple):
    name: str
    note: str
    qoi: QoiVersion
    exp_feat: ExpFeatVersion
    graph_feat: GraphFeatVersion
    reg: RegVersion


PRESETS = {
    "unfiltered": Preset(
        name="unfiltered",
        note="original pipeline, no u_crit regime filter",
        qoi=QoiVersion.v1,
        exp_feat=ExpFeatVersion.v1,
        graph_feat=GraphFeatVersion.v1,
        reg=RegVersion.v1,
    ),
    "u_crit_filtered": Preset(
        name="u_crit_filtered",
        # TODO: why does this have ro be many stings
        note=(
            "qoi v2 applies the u_crit pressure-regime filter. exp_feat v2 and reg v2 are byproducts "
        ),
        qoi=QoiVersion.v2,
        exp_feat=ExpFeatVersion.v2,
        graph_feat=GraphFeatVersion.v3,
        reg=RegVersion.v2,
    ),
}


def get_preset(name: str) -> Preset:
    try:
        return PRESETS[name]
    except KeyError:
        raise ValueError(
            f"unknown preset {name!r}; available: {sorted(PRESETS)}"
        ) from None
