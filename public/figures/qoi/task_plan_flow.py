import json

import matplotlib

matplotlib.use("Agg")
import polars as pl
from cyclopts import App
from loguru import logger
from plan2eplus.ezcase.ez import EZ
from plan2eplus.visuals.data.data_plot import DataPlot
from utils4plots import save_mpl_fig

from nvml import DataPaths as dp
from nvml import dn
from nvml._study.config.cstore import CONFIGS_DICT
from nvml.df_names import dfc
from nvml.io import get_ambient_ds_from_cfg, read_graph
from nvml.artifact_utils.labels import label
from nvml.qoi.viz_plan_flow import (
    representative_snapshot_index,
    subsurface_flow_dataarray,
)
from nvml.rprep.collate import DataSpec, collate_data_from_files
from nvml.settings import settings
from nvml.artifact_utils.typst_table import save_typst_table
from nvml.xr_helpers import add_wind_sector_coord

fig_plans = App("plans")

cfg = CONFIGS_DICT["msd_aug20"]
REG = dp.reg.v4

PERF_METRICS = [
    (dfc.intake, 3),
    (dfc.iz_ratio, 3),
    (dfc.ui, 3),
    (dfc.degree_dom_node, 0),
    (dfc.num_paths, 0),
    (dfc.ww, None),
    (dfc.area, 1),
]


def select_progression(df):
    high = df[df[dfc.intake] >= df[dfc.intake].quantile(0.75)]
    low = df[df[dfc.intake] <= df[dfc.intake].quantile(0.15)]
    all_score = df[[dfc.intake, dfc.iz_ratio, dfc.ui]].rank(pct=True).min(axis=1)
    return [
        ("low_intake", "Low intake", low.sort_values(dfc.intake).iloc[len(low) // 2]),
        ("high_uniformity", "High intake and uniformity", high.loc[high[dfc.ui].idxmax()]),
        ("high_interzonal", "High intake and interzonal flow", high.loc[high[dfc.iz_ratio].idxmax()]),
        ("gold_standard", "High on all metrics", df.loc[all_score.idxmax()]),
    ]


def plan_data_plot(case: EZ, flow_da):
    dpl = DataPlot(case.objects.zones, cardinal_expansion_factor=1.4)
    dpl.plot_zones().plot_zone_names().plot_cardinal_names().plot_subsurfaces_and_surfaces(
        case.objects.airflow_network,
        case.objects.airboundaries,
        case.objects.subsurfaces,
    )
    dpl.plot_connections_with_data(
        flow_da, case.objects.subsurfaces, case.objects.airboundaries
    )
    return dpl


def _metric_value(row, col, precision):
    value = row[col]
    if precision is None:
        return bool(value)
    return int(value) if precision == 0 else round(float(value), precision)


@fig_plans.command()
def progression(wind_drn: str = "N"):
    df = collate_data_from_files(
        DataSpec(
            fexp_const=REG.const_features, fexp_wdep=REG.wdep_features,
            pca=dp.kern.v2.pca_h5, qoi=REG.flow_qoi_dataset, wind_drn=wind_drn,
            kernel="wl", label_scheme="int_ext", num_pcs=5,
        )
    ).to_pandas()
    ambient_ds = add_wind_sector_coord(get_ambient_ds_from_cfg(cfg))
    snapshot_ix = representative_snapshot_index(ambient_ds, wind_drn)
    logger.info(
        f"Snapshot for {wind_drn}: "
        f"{float(ambient_ds[dn.wind_dir].to_numpy()[snapshot_ix]):.0f} deg, "
        f"{float(ambient_ds[dn.wind_speed].to_numpy()[snapshot_ix]):.1f} m/s"
    )
    chosen = select_progression(df)

    for i, (key, name, row) in enumerate(chosen):
        graph = read_graph(cfg.make_graph_path(row[dfc.case_name]))
        case = EZ(cfg.make_case_data(row[dfc.case_name]).idf)
        flow_da = subsurface_flow_dataarray(graph, case.objects.subsurfaces, snapshot_ix)
        dpl = plan_data_plot(case, flow_da)
        dpl.finalize()
        save_mpl_fig(dpl.fig, settings.fig_path("plans", f"progression_{i}_{key}"))

    perf_rows = [
        {"metric": label(col), **{name: _metric_value(row, col, prec) for _, name, row in chosen}}
        for col, prec in PERF_METRICS
    ]
    save_typst_table(
        pl.from_dicts(perf_rows),
        settings.results_path("progression_performance", ext="typ"),
        caption="Performance of the representative plans across the quantities of interest and key layout features.",
        label="progression-performance",
    )
    perf_json = {name: {label(col): _metric_value(row, col, prec) for col, prec in PERF_METRICS} for _, name, row in chosen}
    (settings.path_to_results / "progression_performance.json").write_text(
        json.dumps(perf_json, indent=2)
    )
