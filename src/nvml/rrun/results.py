import polars as pl
from statsmodels.genmod.generalized_linear_model import GLMResultsWrapper


# better approach than named tuple for what will become entries to dataframes
class ModelFitData:
    defn = "defn"
    qoi = "qoi"
    n_features = "n_features"
    features = "features"
    aic = "aic"
    bic = "bic"
    deviance = "deviance"
    null_deviance = "null_deviance"
    explained_deviance = "explained_deviance"
    pseudo_r2 = "pseudo_r2"
    converged = "converged"
    n_iterations = "n_iterations"


class CoeffData:
    defn = "defn"
    qoi = "qoi"
    term = "term"
    coeff = "coef"
    std = "std_err"
    pval = "p_value"
    ci_lower = "ci_lower_95"
    ci_upper = "ci_upper_95"
    # rows added in by model
    intercept = "Intercept"


def get_model_summary_data(
    qoi: str, features: tuple[str, ...], defn: str, res: GLMResultsWrapper
) -> dict:
    mfd = ModelFitData
    return {
        mfd.defn: defn,
        mfd.qoi: qoi,
        mfd.n_features: len(features),
        mfd.features: features,
        mfd.aic: res.aic,
        mfd.bic: res.bic_llf,
        mfd.deviance: res.deviance,
        mfd.null_deviance: res.null_deviance,
        mfd.explained_deviance: 1.0 - (res.deviance / res.null_deviance),
        mfd.pseudo_r2: res.pseudo_rsquared(),
        mfd.converged: bool(res.converged),
        mfd.n_iterations: res.fit_history["iteration"],
    }


def get_coeff_data(
    qoi: str, features: tuple[str, ...], defn: str, res: GLMResultsWrapper
):
    ci = res.conf_int()
    cd = CoeffData

    d = {
        cd.defn: defn,
        cd.qoi: qoi,
        cd.term: res.params.index.to_list(),
        cd.coeff: res.params.to_numpy(),
        cd.std: res.bse.to_numpy(),
        cd.pval: res.pvalues.to_numpy(),
        cd.ci_lower: ci[0].to_numpy(),
        cd.ci_upper: ci[1].to_numpy(),
    }

    sm = get_model_summary_data(qoi, features, defn, res)

    cdf = pl.DataFrame(d)
    sdf = pl.DataFrame([sm])  # as a single record

    return cdf.join(sdf, on=[cd.defn, cd.qoi])
