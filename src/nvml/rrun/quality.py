import numpy as np
import statsmodels.formula.api as smf

from nvml.df_names import dfc


def pca_rhs(num_pcs: int):
    return combine_features([dfc.pc(i) for i in range(num_pcs)])


def multinomial_model(model_def: str, df):
    return smf.mnlogit(model_def, data=df)


QUALITY_EXPLICIT = [
    f"standardize({dfc.num_paths})",
    f"standardize({dfc.degree_dom_node})",
    f"standardize({dfc.avg_path_length})",
    f"standardize({dfc.max_degree_capped})",
    f"standardize({dfc.area})",
]

QUALITY_CLASS_LABELS = ["High interzonal", "High uniformity", "High on both"]


def quality_tiers(df, threshold_q: float):
    high = df[df[dfc.intake] >= df[dfc.intake].quantile(threshold_q)].copy()
    iz_high = high[dfc.iz_ratio] >= high[dfc.iz_ratio].median()
    ui_high = high[dfc.ui] >= high[dfc.ui].median()
    high["quality"] = [
        3 if a and b else 1 if a else 2 if b else 0 for a, b in zip(iz_high, ui_high)
    ]
    return high


def quality_variant_rhs(variant: str, n_pcs: int) -> str:
    explicit = combine_features(QUALITY_EXPLICIT)
    options = {
        "explicit": explicit,
        "pca": pca_rhs(n_pcs),
        "explicit+pca": combine_features([explicit, pca_rhs(n_pcs)]),
        "cluster": "C(cluster)",
        "explicit+cluster": combine_features([explicit, "C(cluster)"]),
    }
    return options[variant]


def fit_quality(tiers, rhs: str):
    return multinomial_model(add_lhs("quality", rhs), tiers).fit(disp=False)


def quality_summary(result) -> dict:
    return {
        "explained_deviance": float(1 - result.llf / result.llnull),
        "aic": float(result.aic),
        "bic": float(result.bic),
        "n": int(result.nobs),
        "converged": bool(result.mle_retvals["converged"]),
    }


def stars(p: float) -> str:
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def quality_coef_frames(result):
    log_odds = result.params.drop(index="Intercept").copy()
    pvals = result.pvalues.drop(index="Intercept").copy()
    log_odds.columns = QUALITY_CLASS_LABELS
    pvals.columns = QUALITY_CLASS_LABELS

    pretty_rows = [pretty_term(f) for f in log_odds.index]
    log_odds.index = pretty_rows
    pvals.index = pretty_rows

    odds = np.exp(log_odds)
    odds_text = odds.apply(lambda col: col.map(lambda v: f"{v:.2f}"))
    star_text = pvals.apply(lambda col: col.map(stars))
    annot = odds_text + star_text
    return log_odds, odds, annot
