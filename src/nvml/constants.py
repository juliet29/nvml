from typing import Literal

QOINames = Literal["intake", "interzonal_ratio", "uniformity_index"]


class DataNames:
    # properties
    is_external = "is_external"
    incident_factor = "incident_factor"

    # flow paths
    edge_name = "edge_name"
    u = "u"
    v = "v"

    # qois
    zone_dimless_flow = "zone_dimless_flow"
    zone_dimless_temp = "zone_dimless_temp"
    zone_inflow = "zone_inflow"
    q_dim_median = "q_dim_median"
    zone_net_flow = "zone_net_flow"
    zone_temp = "temperature"

    # alt qoi+names
    q = "q"  # this is for a single opening
    q_dim = "q_dim"
    t_dim = "t_dim"
    Ri = "Ri"
    theta = "theta"

    # flow qois
    intake: QOINames = "intake"
    izr: QOINames = "interzonal_ratio"
    ui: QOINames = "uniformity_index"
    indoor_quality = "indoor_quality"
    # dist = "dist"
    # cv = "coeff_variation"

    # ambient qois # TODO: where possible, merge these..
    wind_drn = "wind_direction"
    wind_speed = "wind_speed"
    wind_sector = "wind_sector"
    wind_code = "wind_code"
    t_out = "t_out"
    # alt ambient names
    U = "U"
    theta = "theta"
    T = "T"  # exterior

    # qoi assessment
    dT = "dT"

    # coordinates

    case_ix = "case_ix"
    case_name = "case_name"
    space_name = "space_names"
    space_ix = "space_ix"
    datetime = "datetimes"

    # incident angle calc
    xy_vector = "xy_vector"
    edge_num = "edge_num"

    # tsne
    c1 = "coord_1"
    c2 = "coord_2"
    coord = "coord"

    # clustering
    label = "label"
    torch_geometric_graph_label = "y"
    normalized_area = "normalized_area"
    # flow_graph
    flow_graph_data = "data"

    # features
    degree_dom_node = "degree_dom_node"

    # pca / kernel
    components = "components"
    eigenvalues = "eigenvalues"
    kernel = "kernel"
    scheme = "scheme"
