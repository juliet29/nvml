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
    intake = "intake"
    # dist = "dist"
    # cv = "coeff_variation"

    # ambient qois
    wind_dir = "wind_direction"
    wind_speed = "wind_speed"
    wind_sector = "wind_sector"
    wind_code = "wind_code"
    t_out = "t_out"
    # alt ambient names
    U = "U"
    theta = "theta"
    T = "T"  # exterior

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
    # flow_graph
    flow_graph_data = "data"

    # features
    degree_dom_node = "degree_dom_node"

    # pca / kernel # TODO: move here -> duplicate locally
    components = "components"
    eigenvalues = "eigenvalues"


# class FileNames:
#     metrics_path = "cons/metrics.csv"
#     qois_path = "cons/qois.csv"
#     graph_json_path = "data/out.json"
#
#     # cluster q_dim
#     zarr = "out.zarr"
#     ambient = "ambient.nc"
#     general_nc = "out.nc"
#     general_fig = "out.png"
#
#     # nn
#     gnn = "gnn.pt"
#     gnn_best = "gnn_best.pt"
#
#     # regression
#     regression_data = "data.csv"
#     qoi_dataArray = "qoi.nc"
#     tdim_dataArray = "tdim.nc"
#     tdim_zone_dataArray = "tdim_zone.nc"
#
#     # down-sampled to 3hrs
#     qoi_3h_dataArray = "qoi3h.nc"
#     tdim_3h_dataArray = "tdim3h.nc"
#
#     # wl
#     sm_kernel_npy = "sm_kernel.npy"
#     sp_kernel_npy = "sp_kernel.npy"
#     sm_clusters_npy = "sm_clusters.npy"
