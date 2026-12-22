from pathlib import Path

import polars as pl
import polars.selectors as cs
from ptpython.repl import embed  # noqa

from nvml import dfc, dn
from nvml.rprep.reg_sources import FexpxFgraph
from nvml.rrun.pca.find_best import score_and_sort


class DFNames:
    feature = "feature"
    corr = "corr"


dfn = DFNames


def compare_pcas_explicit_features(sources: FexpxFgraph, pca_reg_summary_path: Path):
    def make_comparison(cname: str):
        return reg_df.select(
            pl.corr(cname, col).alias(col) for col in features
        ).insert_column(0, pl.lit(cname).alias(dn.components))

    best_component_names = score_and_sort(pca_reg_summary_path)[dn.components].to_list()
    features = dfc.get_features()  # TODO: smart way to collate names

    reg_df = sources.reg_data().select(features + best_component_names)
    res = pl.concat([make_comparison(i) for i in best_component_names])
    filtered = res.select(
        ~cs.numeric(),
        *[col for col in res.select(cs.numeric()) if (col.abs() > 0.5).any()],
    )
    return filtered
    # embed(globals(), locals(), vi_mode=True)

    # return pl.concat()
