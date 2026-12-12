from cyclopts import App
from icecream import ic
from loguru import logger
from utils4plans.logs import logset
from utils4plots import set_dynamic_params

from p2._settings import settings
from p2.figs_gen import figs_app
from p2.qoi_gen import qoi_app

app = App(name="np")
app.register_install_completion_command()
app.command(figs_app)
app.command(qoi_app)


def main():
    ic.configureOutput(outputFunction=logger.debug)
    logset(to_stderr=True)

    set_dynamic_params(settings.figure_profile)
    app()


if __name__ == "__main__":
    main()
