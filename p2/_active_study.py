from typing import NamedTuple

from plyze.qoi.xarray_helpers import CardinalNameLiteral

from nvml.artifact_utils.provenance import (
    ExpFeatSpec,
    FlowGraphSpec,
    GraphFeatSpec,
    QoiSpec,
    RegimeFilterSpec,
    RegSpec,
    SettingsProvenance,
)
from nvml.fexp.interfaces import ExplicitFeatureDataPaths
from nvml.flearn.interfaces import KernelId
from nvml.rrun.registry import Entry
from nvml.rrun.registry import RegressionRegisty as rr
from p2._settings import Settings, settings
from p2.paths.case_config.cstore import config_for, make_base
from p2.paths.data_paths import DataPaths
from p2.paths.file_names import ExplicitFeaturesDir
from p2.paths.selections import get_preset


class Utils(NamedTuple):
    # if used across multiple sub-command files, can live here
    exp_feat_paths: ExplicitFeaturesDir

    def make_fexp_paths(self):
        ep = self.exp_feat_paths
        return ExplicitFeatureDataPaths(ep.const_features, ep.wdep_features)

    pass


class ActiveStudy(NamedTuple):
    eplus_version: str
    scale: str
    orientation: CardinalNameLiteral
    qois_selection: str
    exp_feat_selection: str
    graph_feat_selection: str
    regression_selection: str
    provenance: SettingsProvenance

    @classmethod
    def build(cls, settings: Settings):
        preset = get_preset(settings.preset)
        return cls(
            settings.eplus_version,
            settings.scale,
            settings.orientation,
            preset.qoi.name,
            preset.exp_feat.name,
            preset.graph_feat.name,
            preset.reg.name,
            settings.provenance,
        )

    @property
    def graph_cfg(self):
        return config_for(self.eplus_version, self.scale, self.orientation)

    @property
    def dp(self) -> DataPaths:
        base = make_base(self.eplus_version, self.scale, self.orientation)
        return DataPaths(settings.path_to_data / base)

    @property
    def qoi_paths(self):
        return self.dp.qois[self.qois_selection]

    @property
    def exp_feat_paths(self):
        return self.dp.exp_feat[self.exp_feat_selection]

    @property
    def graph_feat_paths(self):
        return self.dp.graph_feat[self.graph_feat_selection]

    @property
    def regression_paths(self):
        return self.dp.reg[self.regression_selection]

    @property
    def utils(self):
        return Utils(self.exp_feat_paths)

    ######################################################################
    ##########  Specifications for different parts of the pipeline #######
    ######################################################################

    @property
    def flow_graphs_spec(self):
        # completely dependent on the graph_cfg reaally, although passed vars ARE the source of truth for the cfg selection, so we pass that directly
        return FlowGraphSpec(
            self.eplus_version,
            self.scale,
            self.graph_cfg.orientation,
            self.graph_cfg.heights.window,
            self.graph_cfg.heights.door,
        )

    @property
    def regime_filter_spec(
        self,
    ):
        pr = self.provenance
        return RegimeFilterSpec(pr.Ri_threshold, pr.u_crit_quantile)

    @property
    def qoi_spec(
        self,
    ) -> QoiSpec:
        pr = self.provenance
        return QoiSpec(
            self.flow_graphs_spec,
            self.qois_selection,
            regime_filter=RegimeFilterSpec(pr.Ri_threshold, pr.u_crit_quantile),
        )

    @property
    def exp_feat_spec(self) -> ExpFeatSpec:
        return ExpFeatSpec(self.flow_graphs_spec, self.exp_feat_selection)

    def graph_feat_spec(self, kid: KernelId) -> GraphFeatSpec:
        return GraphFeatSpec(
            self.flow_graphs_spec, self.graph_feat_selection, kid.kernel, kid.scheme
        )

    def reg_spec(
        self,
        feat_type: Entry,
        qoi_name: str,
        wind_drn: str,
        kid: KernelId | None = None,
    ) -> RegSpec:
        is_pca = kid is not None
        is_indoor = feat_type == rr.fexp.indoor_coeffs
        features = self.graph_feat_spec(kid) if is_pca else self.exp_feat_spec
        return RegSpec(
            qoi=self.qoi_spec,
            features=features,
            feat_type=feat_type,
            qoi_name=qoi_name,
            wind_drn=wind_drn,
            random_state=self.provenance.random_state,
            explicit_feature_max_corr=(
                None
                if is_pca or is_indoor
                else self.provenance.explicit_feature_max_corr
            ),
            indoor_intake_threshold=(
                self.provenance.indoor_intake_threshold if is_indoor else None
            ),
        )


active_study = ActiveStudy.build(settings)
