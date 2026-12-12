from typing import NamedTuple

from p2.paths.case_config.cstore import CONFIGS_DICT, is_config_name
from p2.paths.data_paths import DataPaths
from p2.settings import Settings


class ActivePaths(NamedTuple):
    data_paths: DataPaths
    graph_cfg_selection: str
    regression_selection: str
    kernel_selection: str

    @property
    def graph_cfg(self):
        if is_config_name(self.graph_cfg_selection):
            return CONFIGS_DICT[self.graph_cfg_selection]
        else:
            raise KeyError(self.graph_cfg_selection)

    @property
    def regressions(self):
        return self.data_paths.reg()[self.regression_selection]

    @property
    def kernel(self):
        return self.data_paths.kern()[self.kernel_selection]

    @classmethod
    def build(cls, data_paths: DataPaths, settings: Settings):
        return cls(
            data_paths,
            settings.graph_cfg_selection,
            settings.regression_selection,
            settings.kernel_selection,
        )
