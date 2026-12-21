from cyclopts import App
from icecream import ic
from loguru import logger
from utils4plans.logs import logset
from utils4plots import set_dynamic_params

from p2._settings import settings
from p2.case_gen import case_app
from p2.fexp_gen import fexp_app
from p2.fgraph_gen import fgraph_app
from p2.qoi_gen import qoi_app
from p2.rprep_gen import rprep_app
from p2.rrun_gen import rrun_app
from p2.study_gen import study_app

app = App(name="np")
app.register_install_completion_command()
# setup and versioning
app.command(study_app)
app.command(case_app)
# regression inputs
app.command(qoi_app)
app.command(fexp_app)
app.command(fgraph_app)
# regressions and prep
app.command(rprep_app)
app.command(rrun_app)


def main():
    ic.configureOutput(outputFunction=logger.debug)
    logset(to_stderr=True)

    set_dynamic_params(settings.figure_profile)
    app()


if __name__ == "__main__":
    main()
