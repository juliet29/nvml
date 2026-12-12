from cyclopts import App

case_app = App(
    name="case",
    help="Generate flow graphs from plan2eplus cases, preview associated figures.",
)


@case_app.command()
def make_flow_graphs():
    pass
