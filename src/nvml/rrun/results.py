import polars as pl

from nvml.rrun.model_types import ModelNames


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
    mn_class = "class"
    term = "term"
    coeff = "coef"
    std = "std_err"
    pval = "p_value"
    ci_lower = "ci_lower_95"
    ci_upper = "ci_upper_95"
    intercept = "Intercept"


class ResultExtractor:
    def __init__(self, qoi, features, defn, res):
        self.qoi = qoi
        self.features = features
        self.defn = defn
        self.res = res

    def summary(self) -> dict: ...

    def coeff_rows(self) -> pl.DataFrame: ...

    def table(self) -> pl.DataFrame:
        summary = pl.DataFrame([self.summary()])
        return self.coeff_rows().join(summary, on=[CoeffData.defn, CoeffData.qoi])


class GlmExtractor(ResultExtractor):
    def summary(self):
        res, mfd = self.res, ModelFitData
        return {
            mfd.defn: self.defn,
            mfd.qoi: self.qoi,
            mfd.n_features: len(self.features),
            mfd.features: self.features,
            mfd.aic: res.aic,
            mfd.bic: res.bic_llf,
            mfd.deviance: res.deviance,
            mfd.null_deviance: res.null_deviance,
            mfd.explained_deviance: 1.0 - (res.deviance / res.null_deviance),
            mfd.pseudo_r2: res.pseudo_rsquared(),
            mfd.converged: bool(res.converged),
            mfd.n_iterations: res.fit_history["iteration"],
        }

    def coeff_rows(self):
        cd, res = CoeffData, self.res
        ci = res.conf_int()
        return pl.DataFrame(
            {
                cd.defn: self.defn,
                cd.qoi: self.qoi,
                cd.term: res.params.index.to_list(),
                cd.coeff: res.params.to_numpy(),
                cd.std: res.bse.to_numpy(),
                cd.pval: res.pvalues.to_numpy(),
                cd.ci_lower: ci[0].to_numpy(),
                cd.ci_upper: ci[1].to_numpy(),
            }
        )


class MultinomialExtractor(ResultExtractor):
    def summary(self):
        res, mfd = self.res, ModelFitData
        return {
            mfd.defn: self.defn,
            mfd.qoi: self.qoi,
            mfd.n_features: len(self.features),
            mfd.features: self.features,
            mfd.aic: res.aic,
            mfd.bic: res.bic,
            mfd.explained_deviance: float(1.0 - res.llf / res.llnull),
            mfd.pseudo_r2: float(res.prsquared),
            mfd.converged: bool(res.mle_retvals["converged"]),
        }

    def coeff_rows(self):
        cd, res = CoeffData, self.res
        params, bse, pvals = res.params, res.bse, res.pvalues
        terms = params.index.to_list()

        def rows_for_class(class_col):
            coef = params[class_col].to_numpy()
            se = bse[class_col].to_numpy()
            return pl.DataFrame(
                {
                    cd.defn: self.defn,
                    cd.qoi: self.qoi,
                    cd.mn_class: str(class_col),
                    cd.term: terms,
                    cd.coeff: coef,
                    cd.std: se,
                    cd.pval: pvals[class_col].to_numpy(),
                    cd.ci_lower: coef - 1.96 * se,
                    cd.ci_upper: coef + 1.96 * se,
                }
            )

        return pl.concat([rows_for_class(c) for c in params.columns])


EXTRACTORS: dict[ModelNames, type[ResultExtractor]] = {
    "gamma": GlmExtractor,
    "gaussian": GlmExtractor,
    "binomial": GlmExtractor,
    "multinomial": MultinomialExtractor,
}
