from plyze.qoi.xarray_helpers import CardinalNameLiteral

from nvml import dn
from nvml.xr_helpers import WindDirectionBinNames

direction_map: dict[WindDirectionBinNames, CardinalNameLiteral] = {
    "N": "NORTH",
    "E": "EAST",
    "S": "SOUTH",
    "W": "WEST",
}


class dfc:
    case_name = (
        "case_name"  # TODO: create as much agreement with constants as possible..
    )
    wind_sector = dn.wind_sector

    # qoi
    intake = "intake"
    iz_ratio = "interzonal_ratio"
    ui = "uniformity_index"

    # bulk
    area = "area"
    num_rooms = "num_rooms"

    # graph theory
    avg_edges_per_node = "avg_edges_per_node"
    max_degree = "max_degree"
    max_degree_capped = "max_degree_capped"

    node_connectivity = "node_connectivity"
    fraction_connected_nodes = "fraction_connected_nodes"
    n_components = "n_components"

    # paths
    num_paths = "num_paths"
    avg_path_length = "avg_path_length"
    len_shortest_path = "len_shortest_path"
    degree_dom_node = "degree_dom_node"

    # coincidence
    ww = "windward"
    lw = "leeward"
    sd = "side"

    # learned
    cluster = "cluster"

    @classmethod
    def get_general(cls):
        return [cls.area, cls.num_rooms]

    @classmethod
    def get_graph_theory(cls):
        return [
            cls.avg_edges_per_node,
            cls.max_degree,
            cls.node_connectivity,
            cls.fraction_connected_nodes,
            cls.n_components,
        ]

    @classmethod
    def get_paths(cls):
        return [
            cls.num_paths,
            cls.avg_path_length,
            cls.len_shortest_path,
            cls.degree_dom_node,
        ]

    @classmethod
    def get_coincidence(cls):
        return [cls.ww, cls.lw, cls.sd]

    @classmethod
    def get_features(cls):
        return (
            cls.get_general()
            + cls.get_graph_theory()
            + cls.get_paths()
            + cls.get_coincidence()
        )

    @classmethod
    def get_feature_groups(cls):
        return {
            "Bulk Plan": cls.get_general(),
            "Graph theory": cls.get_graph_theory(),
            "Paths (for North direction)": cls.get_paths(),
            "Coincidence (for North direction)": cls.get_coincidence(),
        }

    @classmethod
    def get_qois(cls):
        return [cls.intake, cls.iz_ratio, cls.ui]

    @classmethod
    def pc(cls, v: int):
        return f"{dn.components}_{v}"

    @classmethod
    def all_params(cls, v: int):
        pcs = [cls.pc(i) for i in range(v)]
        return cls.get_features() + pcs
