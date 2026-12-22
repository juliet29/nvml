from itertools import chain, combinations
from typing import Iterable

from nvml import dfc

# eventually this goes into public or a cli..


def powerset(iterable, begin: int = 1, end: int | None = None):
    "powerset([1,2,3]) -> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)"
    # if len(iterable) > 6:
    #     raise ValueError(f"{len(iterable)} > 6: going to produce more than 64 groups!")
    s = list(iterable)
    end = len(s) if end is None else end

    return chain.from_iterable(combinations(s, r) for r in range(begin, end + 1))


def combine_features(features: Iterable[str]):
    return " + ".join(features)


def add_lhs(y: str, feature_string: str):
    return f"{y} ~ {feature_string}"


def make_defn(qoi: str, group: tuple[str, ...]):
    defn = add_lhs(qoi, combine_features(group))
    return defn


def replace_capped_features(fs: list[str]):
    return [f"C({dfc.max_degree_capped})" if f == dfc.max_degree else f for f in fs]


# def qoi_from_defn(defn: str):
#     lhs = defn.split(" ~", 1)[0]
#     return lhs
#
#
# def features_from_defn(defn: str) -> list[str]:
#     rhs = defn.split("~", 1)[1]
#     return [term.strip() for term in rhs.split("+")]
#
