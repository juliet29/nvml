from cyclopts import App
from icecream import ic
from loguru import logger
from utils4plans.logs import logset
from utils4plots import set_dynamic_params

from nvml.settings import settings
from public.data.models.task_glm_models import glm
from public.data.task_features import features
from public.data.task_flow_qoi import qois
from public.figures.features.task_corr import fig_feature_corr
from public.figures.graph_rep.task_learned import fig_learned
from public.figures.models.task_coeffs import fig_coeffs
from public.figures.qoi.task_plan_flow import fig_plans
from public.figures.qoi.task_valid import fig_qoi_valid
from public.results.task_tables import tables

app = App()
app.command(qois)
app.command(features)
app.command(glm)
app.command(tables)

figs = App("figs")
app.command(figs)

figs.command(fig_qoi_valid)
figs.command(fig_feature_corr)
figs.command(fig_coeffs)
figs.command(fig_learned)
figs.command(fig_plans)


def main():
    ic.configureOutput(outputFunction=logger.debug)
    logset(to_stderr=True)

    set_dynamic_params(settings.figure_profile)
    app()


if __name__ == "__main__":
    main()
