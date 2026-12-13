from typing import NamedTuple

from p2._settings import Settings, settings
from p2.paths.case_config.cstore import CONFIGS_DICT, is_config_name
from p2.paths.data_paths import DataPaths


class ActivePaths(NamedTuple):
    graph_cfg_selection: str
    qois_selection: str
    exp_feat_selection: str
    graph_feat_selection: str
    regression_selection: str

    @property
    def graph_cfg(self):
        if is_config_name(self.graph_cfg_selection):
            return CONFIGS_DICT[self.graph_cfg_selection]
        else:
            raise KeyError(self.graph_cfg_selection)

    @property
    def qois(self):
        return DataPaths.qois()[self.qois_selection]

    @property
    def exp_feat(self):
        return DataPaths.exp_feat()[self.exp_feat_selection]

    @property
    def graph_feat(self):
        return DataPaths.graph_feat()[self.graph_feat_selection]

    @property
    def regressions(self):
        return DataPaths.reg()[self.regression_selection]

    @classmethod
    def build(cls, settings: Settings):
        return cls(
            settings.graph_cfg_selection,
            settings.qois_selection,
            settings.exp_feat_selection,
            settings.graph_feat_selection,
            settings.regression_selection,
        )


acp = ActivePaths.build(settings)
