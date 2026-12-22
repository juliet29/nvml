from pathlib import Path
from typing import NamedTuple

from plyze.qoi.xarray_helpers import CardinalNameLiteral

from nvml.artifact_utils.provenance import (
    CombinedFeatSpec,
    ExpFeatSpec,
    FlowGraphSpec,
    GraphFeatSpec,
    QoiSpec,
    RegimeFilterSpec,
    RegSpec,
    SettingsProvenance,
)
from nvml.fexp.interfaces import ExplicitFeatureDataPaths, FexpSource
from nvml.flearn.interfaces import FgraphSource, KernelId
from nvml.rprep.reg_sources import QOIxFeatures, QOIxFexp, QOIxFgraph
from nvml.rrun.registry import Entry
from nvml.rrun.registry import RegressionRegisty as rr
from nvml.xr_helpers import WindDirectionBinNames
from p2._settings import Settings, settings
from p2.paths.case_config.cstore import config_for, make_base
from p2.paths.data_paths import DataPaths
from p2.paths.selections import get_preset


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
        return Utils(self)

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
        is_combined = feat_type == rr.pca.fexp_pca
        is_pca = kid is not None and not is_combined
        is_indoor = feat_type == rr.fexp.indoor_coeffs
        if is_combined:
            assert kid is not None
            features = CombinedFeatSpec(self.graph_feat_spec(kid), self.exp_feat_spec)
        elif is_pca:
            assert kid is not None
            features = self.graph_feat_spec(kid)
        else:
            features = self.exp_feat_spec
        return RegSpec(
            qoi=self.qoi_spec,
            features=features,
            feat_type=feat_type,
            qoi_name=qoi_name,
            wind_drn=wind_drn,
            random_state=self.provenance.random_state,
            explicit_feature_max_corr=(
                None
                if is_pca or is_indoor or is_combined
                else self.provenance.explicit_feature_max_corr
            ),
            indoor_intake_threshold=(
                self.provenance.indoor_intake_threshold if is_indoor else None
            ),
        )


class Utils(NamedTuple):
    acy: ActiveStudy

    def make_fexp_paths(self) -> ExplicitFeatureDataPaths:
        ep = self.acy.exp_feat_paths
        return ExplicitFeatureDataPaths(ep.const_features, ep.wdep_features)

    def fexp(self, wind_drn: WindDirectionBinNames) -> FexpSource:
        return FexpSource(self.make_fexp_paths(), wind_drn)

    def fgraph(self, kid: KernelId) -> FgraphSource:
        gp = self.acy.graph_feat_paths
        return FgraphSource(gp.pca_h5, gp.case_names, kid)

    def qoi_x_fexp(self, wind_drn: WindDirectionBinNames) -> QOIxFexp:
        return QOIxFexp(self.fexp(wind_drn), self.acy.qoi_paths.dataset)

    def qoi_x_fgraph(
        self, kid: KernelId, wind_drn: WindDirectionBinNames
    ) -> QOIxFgraph:
        return QOIxFgraph(self.fgraph(kid), self.acy.qoi_paths.dataset, wind_drn)

    def qoi_x_both(
        self, kid: KernelId, wind_drn: WindDirectionBinNames
    ) -> QOIxFeatures:
        return QOIxFeatures(
            self.acy.qoi_paths.dataset, self.fgraph(kid), self.fexp(wind_drn)
        )

    def reg_path(
        self,
        entry: Entry,
        qoi_name: str,
        wind_drn: str,
        kid: KernelId | None = None,
    ) -> tuple[Path, RegSpec]:
        spec = self.acy.reg_spec(entry, qoi_name, wind_drn, kid)
        return self.acy.regression_paths.reg_result(*spec.file_name_components), spec

    def in_out_paths(
        self,
        in_: Entry,
        out: Entry,
        qoi_name: str,
        wind_drn: str,
        kid: KernelId | None = None,
    ) -> tuple[Path, Path, RegSpec]:
        in_path, _ = self.reg_path(in_, qoi_name, wind_drn, kid)
        out_path, out_spec = self.reg_path(out, qoi_name, wind_drn, kid)
        return in_path, out_path, out_spec

    def best_model_ref_path(self, qoi_name: str) -> Path:
        pr = self.acy.provenance
        ref_study = self.acy._replace(orientation=pr.best_model_reference_orientation)
        path, _ = ref_study.utils.reg_path(
            rr.fexp.best_model_selection, qoi_name, pr.best_model_reference_wind_drn
        )
        return path


active_study = ActiveStudy.build(settings)
