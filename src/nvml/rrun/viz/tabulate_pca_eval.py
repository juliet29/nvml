import polars as pl
import statsmodels.api as sm

from nvml.artifact_utils.labels import label
from nvml.flearn.interfaces import KernelId
from nvml.rrun.pca.eval_reg import PC_TOKEN, best_model_per_n
from nvml.rrun.results import ModelFitData as mfd

FEATURE = "feature"


def tabulate_pca_eval(
    cells: list[tuple[KernelId, pl.DataFrame, pl.DataFrame]],
) -> pl.DataFrame:
    def best_model_features(summary: pl.DataFrame, keep_pcs: bool) -> list[str]:
        best = best_model_per_n(summary, pcs_allowed=keep_pcs)
        selected = {f for row in best[mfd.features].to_list() for f in row}
        is_pc = [f for f in selected if f.startswith(PC_TOKEN)]
        is_explicit = [f for f in selected if not f.startswith(PC_TOKEN)]
        return sorted(is_pc if keep_pcs else is_explicit)

    def reconstruction_r2(
        reg_data: pl.DataFrame, pcs: list[str], feature: str
    ) -> float:
        design = sm.add_constant(reg_data.select(pcs).to_numpy())
        return round(sm.OLS(reg_data[feature].to_numpy(), design).fit().rsquared, 3)

    explicit_features = best_model_features(cells[0][1], keep_pcs=False)

    r2_by_kernel: dict[str, list[float]] = {}

    def reconstruct(cell: tuple[KernelId, pl.DataFrame, pl.DataFrame]):
        kid, summary, reg_data = cell
        pcs = best_model_features(summary, keep_pcs=True)
        r2_by_kernel[label(kid.kernel)] = [
            reconstruction_r2(reg_data, pcs, feature) for feature in explicit_features
        ]

    for cell in cells:
        reconstruct(cell)

    table = pl.DataFrame(
        {FEATURE: [label(f) for f in explicit_features], **r2_by_kernel}
    )
    return table.sort(label(cells[0][0].kernel), descending=True)
