from cyclopts import App

figs_app = App(name="figs", help="Command to make final figs for publication")

# making list of makes, with an only flag for selection..


@figs_app.command()
def test():
    return "hello"
