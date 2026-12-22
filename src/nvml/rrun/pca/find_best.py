from collections import Counter
from pathlib import Path

import polars as pl
from ptpython.repl import embed  # noqa
from utils4plans.lists import chain_flatten

from nvml import dn
from nvml.rrun.results import ModelFitData as mfd

FREQ = "freq"
N_LISTS = "n_lists"
WEIGHTED_FREQ = "weighted_freq"


def handle(df: pl.DataFrame, nf: int):
    res = (
        df.filter(pl.col(mfd.n_features) == nf)
        .select(mfd.features)
        .to_series()
        .to_list()
    )
    n_lists = len(res)
    all_comps = chain_flatten(res)
    cnt = Counter(all_comps)
    freq = {comp: n / n_lists for comp, n in cnt.items()}
    return freq


def get_best_components(path: Path):
    df = pl.read_parquet(path).filter(
        pl.col(mfd.explained_deviance)
        >= pl.col(mfd.explained_deviance).quantile(0.75).over(mfd.n_features)
    )

    largest_n_features = df[mfd.n_features].max()
    assert isinstance(largest_n_features, int)
    data = {i: handle(df, i) for i in range(1, largest_n_features + 1)}
    res = pl.DataFrame(
        [{mfd.n_features: n, **frequencies} for n, frequencies in data.items()]
    )  # TODO: this could be a plot output.. # thread this to scores, can integrate long from below if needed

    return res


def score_and_sort(path: Path):  # filtering reg path
    # read in pca regression results
    n_lists = (
        pl.read_parquet(path).group_by(mfd.n_features).len().rename({"len": N_LISTS})
    )
    df = get_best_components(path)

    # pivot and drop empty (n_feature, componen pairs) => component doesn't show up as top performer at this n_feature
    long = (
        df.unpivot(index=mfd.n_features, variable_name=dn.components, value_name=FREQ)
        .drop_nulls(FREQ)
        .join(n_lists, on=mfd.n_features)
    )
    scores = (
        long.group_by(dn.components)
        .agg(
            pl.col(FREQ).mean(),
            ((pl.col(FREQ) * pl.col(N_LISTS)).sum() / pl.col(N_LISTS).sum()).alias(
                WEIGHTED_FREQ
            ),
        )
        .sort(WEIGHTED_FREQ, descending=True)
    )
    return scores  # TODO: test how this is shown..


# scoring based on frequency of appearance among top performing regressions..
