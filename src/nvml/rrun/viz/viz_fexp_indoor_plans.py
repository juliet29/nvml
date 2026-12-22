import polars as pl
from plan2eplus.ezcase.ez import EZ
from plan2eplus.visuals.data.data_plot import DataPlot

from nvml.cases.case_config import MakeConfig
from nvml.df_names import dfc
from nvml.io import get_ambient_ds_from_cfg, read_graph
from nvml.qoi.viz.viz_plan_flow import (
    representative_snapshot_index,
    subsurface_flow_dataarray,
)
from nvml.xr_helpers import add_wind_sector_coord


def select_progression(df: pl.DataFrame) -> list[tuple[str, str, dict]]:
    intake_hi = df[dfc.intake].quantile(0.75)
    intake_lo = df[dfc.intake].quantile(0.15)
    high = df.filter(pl.col(dfc.intake) >= intake_hi)
    low = df.filter(pl.col(dfc.intake) <= intake_lo).sort(dfc.intake)

    def rank_pct(col: str):
        return pl.col(col).rank() / pl.len()

    gold = df.with_columns(
        pl.min_horizontal(
            rank_pct(dfc.intake), rank_pct(dfc.iz_ratio), rank_pct(dfc.ui)
        ).alias("_gold")
    ).sort("_gold", descending=True)

    return [
        ("low_intake", "Low intake", low.row(low.height // 2, named=True)),
        (
            "high_uniformity",
            "High intake and uniformity",
            high.sort(dfc.ui, descending=True).row(0, named=True),
        ),
        (
            "high_interzonal",
            "High intake and interzonal flow",
            high.sort(dfc.iz_ratio, descending=True).row(0, named=True),
        ),
        ("gold_standard", "High on all metrics", gold.row(0, named=True)),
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


def plot_progression_plan(cfg: MakeConfig, case_name: str, ambient_ds, snapshot_ix: int):
    graph = read_graph(cfg.make_graph_path(case_name))
    case = EZ(cfg.make_case_data(case_name).idf)
    flow_da = subsurface_flow_dataarray(graph, case.objects.subsurfaces, snapshot_ix)
    dpl = plan_data_plot(case, flow_da)
    dpl.finalize()
    dpl.fig.suptitle(case_name)
    return dpl.fig


def plot_progression_plans(cfg: MakeConfig, progression_df: pl.DataFrame, wind_drn: str):
    ambient = add_wind_sector_coord(get_ambient_ds_from_cfg(cfg))
    snapshot_ix = representative_snapshot_index(ambient, wind_drn)
    chosen = select_progression(progression_df)
    figs = [
        plot_progression_plan(cfg, row[dfc.case_name], ambient, snapshot_ix)
        for _, _, row in chosen
    ]
    labels = [key for key, _, _ in chosen]
    return figs, labels
