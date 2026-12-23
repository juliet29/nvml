import numpy as np
import polars as pl
import statsmodels.api as sm

from nvml.artifact_utils.labels import label
from nvml.df_names import dfc
from nvml.rrun.pca.eval_reg import cross_validated_dev_explained

CANDIDATE_FEATURES = [
    dfc.num_rooms,
    dfc.fraction_connected_nodes,
    dfc.max_degree,
    dfc.degree_dom_node,
    dfc.num_paths,
    dfc.avg_path_length,
    dfc.len_shortest_path,
    dfc.area,
    dfc.ww,
]

QOI = "qoi"
N = "n"
FEATURES = "features"
D2 = "d2"
CV_D2 = "cv_d2"


def tabulate_qoi_models(
    reg_data: pl.DataFrame,
    gate_quantile: float,
    random_state: int,
    n_splits: int = 5,
    max_features: int = 5,
    min_gain: float = 0.005,
) -> pl.DataFrame:
    frame = reg_data.with_columns(pl.col(dfc.ww).cast(pl.Float64))
    candidates = [f for f in CANDIDATE_FEATURES if f in frame.columns]

    def in_sample_d2(subset: pl.DataFrame, response: str, features: list[str]) -> float:
        family = sm.families.Binomial()
        design = sm.add_constant(subset.select(features).to_numpy())
        response_values = subset[response].to_numpy()
        model = sm.GLM(response_values, design, family=family).fit()
        null = sm.GLM(
            response_values, np.ones((len(response_values), 1)), family=family
        ).fit()
        return 1.0 - model.deviance / null.deviance

    def forward_select(subset: pl.DataFrame, response: str) -> tuple[list[str], float]:
        chosen: list[str] = []
        best = 0.0
        while len(chosen) < max_features:
            gain, feature = max(
                (in_sample_d2(subset, response, chosen + [f]), f)
                for f in candidates
                if f not in chosen
            )
            if gain - best < min_gain:
                break
            chosen.append(feature)
            best = gain
        return chosen, best

    def model_row(name: str, subset: pl.DataFrame, response: str) -> dict:
        features, d2 = forward_select(subset, response)
        cv_d2 = cross_validated_dev_explained(
            subset, response, tuple(features), "binomial", n_splits, random_state
        )
        return {
            QOI: name,
            N: subset.height,
            FEATURES: ", ".join(label(f) for f in features),
            D2: round(d2, 3),
            CV_D2: round(cv_d2, 3),
        }

    intake_cutoff = frame[dfc.intake].quantile(gate_quantile)
    izr_gated = frame.filter(pl.col(dfc.intake) >= intake_cutoff)
    ui_positive = frame.filter(pl.col(dfc.ui) > 0)

    rows = [
        model_row(f"{label(dfc.iz_ratio)} (gated)", izr_gated, dfc.iz_ratio),
        model_row(f"{label(dfc.ui)} (positive)", ui_positive, dfc.ui),
    ]
    return pl.DataFrame(rows)
