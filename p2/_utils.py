import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from ptpython.repl import embed


def show_or_save(fig: Figure, save: bool, name: str):
    matplotlib.use("module://matplotlib-backend-kitty")
    if save:
        pass  # TODO: save to temp, maybe with random name?

    else:
        plt.show()

    pass


# TODO: use parts concept heavily!
def drop_into_ptpython():
    embed(globals(), locals(), vi_mode=True)
