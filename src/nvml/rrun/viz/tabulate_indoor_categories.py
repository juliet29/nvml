import numpy as np
import polars as pl
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from nvml import dn
from nvml.artifact_utils.labels import pretty_term
from nvml.rrun.fexp.indoor_reg import (
    MN_MODELS,
    QUALITY_CLASS_LABEL_BY_ID,
    MnModelKey,
    quality_tiers,
)

TIER = "tier"
CV_AUC = "cv_auc"
DRIVERS = "significant_drivers"


def tabulate_indoor_categories(
    reg_data: pl.DataFrame,
    threshold_q: float,
    random_state: int,
    n_splits: int = 5,
    model_key: MnModelKey = "UPDATED",
    alpha: float = 0.1,
) -> pl.DataFrame:
    tiers = quality_tiers(reg_data, threshold_q).to_pandas()
    formula = f"{dn.indoor_quality} ~ " + " + ".join(MN_MODELS[model_key])
    categories = sorted(tiers[dn.indoor_quality].unique())
    non_baseline = categories[1:]
    full = smf.mnlogit(formula, tiers).fit(disp=False)

    def cv_auc(tier_value: int) -> float:
        in_tier = (tiers[dn.indoor_quality].to_numpy() == tier_value).astype(int)
        predicted = np.zeros(len(tiers))
        predict_col = categories.index(tier_value)
        splitter = StratifiedKFold(n_splits, shuffle=True, random_state=random_state)
        for train_idx, test_idx in splitter.split(tiers, in_tier):
            fitted = smf.mnlogit(formula, tiers.iloc[train_idx]).fit(disp=False)
            probs = fitted.predict(tiers.iloc[test_idx])
            predicted[test_idx] = probs.iloc[:, predict_col].to_numpy()
        return round(roc_auc_score(in_tier, predicted), 3)

    def significant_drivers(tier_value: int) -> str:
        params_col = full.params.columns[categories.index(tier_value) - 1]
        coefs, pvals = full.params[params_col], full.pvalues[params_col]
        significant = [
            f"{pretty_term(term)} ({np.exp(coefs[term]):.2f})"
            for term in coefs.index
            if term != "Intercept" and pvals[term] < alpha
        ]
        return ", ".join(significant)

    def tier_row(tier_value: int) -> dict:
        return {
            TIER: QUALITY_CLASS_LABEL_BY_ID[str(tier_value)],
            CV_AUC: cv_auc(tier_value),
            DRIVERS: significant_drivers(tier_value),
        }

    return pl.DataFrame([tier_row(t) for t in non_baseline])
