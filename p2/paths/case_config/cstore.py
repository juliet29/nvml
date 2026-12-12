from typing import Literal, TypeGuard, get_args

import polars as pl

from nvml.case_config import MakeConfig

# from nvml._study._root.paths import PATH_TO_MSD_TEMP, PATH_TO_TEMP
from p2.paths.case_config.case_50 import case_names_50
from p2._settings import settings


class FlowGraphs:
    base = settings.path_to_data / "flow_graphs"
    test = base / "fg_test_1"
    jun24_3 = base / "fg_260624_3"
    jun30_50 = base / "fg_260630_50"
    aug20 = base / "fg_260820"


test_create_config = MakeConfig(
    eplus_model_source=settings.msd_eplus_v1,
    case_names=["100268"],
    data_store=FlowGraphs.test,
)

jun24config = MakeConfig(
    eplus_model_source=settings.msd_eplus_v1,
    case_names=["100268", "100275", "100306"],
    data_store=FlowGraphs.jun24_3,
)

case50 = MakeConfig(
    eplus_model_source=settings.msd_eplus_v1,
    case_names=case_names_50,
    data_store=FlowGraphs.jun30_50,
)


def get_msd_cases_config():
    path = settings.msd_eplus_v2
    cases_file = path / settings.case_names_file
    case_names = (
        pl.read_csv(cases_file, has_header=False).to_series().cast(pl.String).to_list()
    )
    msd_cases = MakeConfig(
        eplus_model_source=path,
        case_names=case_names,
        data_store=FlowGraphs.aug20,
        sql_file_name="results/eplusout.sql",
    )

    return msd_cases


ConfigNames = Literal["jun24", "case50", "msd_aug20", "test_create"]


def is_config_name(val: str) -> TypeGuard[ConfigNames]:
    VALID_CONFIGS: set[str] = set(get_args(ConfigNames))
    return val in VALID_CONFIGS


CONFIGS_DICT: dict[ConfigNames, MakeConfig] = {
    "jun24": jun24config,
    "test_create": test_create_config,
    "case50": case50,
    "msd_aug20": get_msd_cases_config(),
}
