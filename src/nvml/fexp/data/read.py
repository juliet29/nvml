import polars as pl

from nvml import dfc
from nvml.df_names import direction_map
from nvml.fexp.data.interfaces import RegDataPaths
from nvml.xr_helpers import WindDirectionBinNames  # TODO: should be wind named


def prepare_exp_features_df(rdp: RegDataPaths, wind_dir: WindDirectionBinNames):
    if wind_dir in direction_map.keys():
        long_card_drn = direction_map.get(wind_dir)
        wdf = rdp.fw.filter(pl.col(dfc.wind_sector) == long_card_drn)
        df = rdp.fc.join(wdf, on=dfc.case_name)
    else:
        df = rdp.fc

    return df
