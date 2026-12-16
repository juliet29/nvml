from itertools import chain, combinations
from typing import Iterable

from nvml.df_names import dfc

# eventually this goes into public or a cli..


def powerset(iterable):
    "powerset([1,2,3]) -> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)"
    # if len(iterable) > 6:
    #     raise ValueError(f"{len(iterable)} > 6: going to produce more than 64 groups!")

    s = list(iterable)
    return chain.from_iterable(combinations(s, r) for r in range(1, len(s) + 1))


def combine_features(features: Iterable[str]):
    return " + ".join(features)


def add_lhs(y: str, feature_string: str):
    return f"{y} ~ {feature_string}"


def simple():  # will return a list of ModelDefs
    # lets say want to test power set of a group on all qois
    # qois = dfc.get_qois()

    features = [dfc.area, dfc.degree_dom_node, dfc.avg_path_length]
    combos = powerset(features)
    strs = [combine_features(i) for i in combos]

    name = "intake_simple"

    return [add_lhs(dfc.intake, i) for i in strs], name


def hand_crafted_rhs():
    features = [
        dfc.area,
        dfc.num_rooms,
        dfc.num_paths,
        dfc.avg_path_length,
        dfc.degree_dom_node,
        dfc.ww,
        dfc.lw,
        dfc.sd,
    ]
    return combine_features(features)


def boosted_rhs():
    transformed = [
        f"np.log({dfc.area})",
        f"np.log({dfc.num_rooms})",
        f"np.log1p({dfc.num_paths})",
        f"np.log1p({dfc.avg_path_length})",
        f"bs({dfc.degree_dom_node}, df=3)",
        dfc.ww,
        dfc.lw,
        dfc.sd,
    ]
    return combine_features(transformed)


def pca_rhs(num_pcs: int):
    return combine_features([dfc.pc(i) for i in range(num_pcs)])


def feature_tier_rhs(num_pcs: int) -> dict[str, str]:
    boosted = boosted_rhs()
    return {
        "hand_crafted": hand_crafted_rhs(),
        "boosted": boosted,
        "boosted_pca": combine_features([boosted, pca_rhs(num_pcs)]),
    }


def qoi_tier_defns(num_pcs: int):
    tiers = feature_tier_rhs(num_pcs)
    defns = [add_lhs(qoi, rhs) for qoi in dfc.get_qois() for rhs in tiers.values()]
    return defns, "qoi_tiers"


CORE_FEATURES = [
    dfc.num_paths,
    dfc.degree_dom_node,
    dfc.avg_path_length,
    dfc.max_degree,
    dfc.area,
    dfc.ww,
]

AREA_SCALE = 10


def baseline_terms():
    return [
        dfc.num_paths,
        dfc.degree_dom_node,
        dfc.avg_path_length,
        f"C({dfc.max_degree_capped})",
        f"I({dfc.area} / {AREA_SCALE})",
        dfc.ww,
    ]


def baseline_rhs():
    return combine_features(baseline_terms())


def conditional_rhs():
    return combine_features([t for t in baseline_terms() if t != dfc.ww])


FEATURE_BLOCKS = {
    "general": [f"I({dfc.area} / {AREA_SCALE})", dfc.num_rooms],
    "graph": [dfc.avg_edges_per_node, f"C({dfc.max_degree_capped})"],
    "paths": [dfc.num_paths, dfc.avg_path_length, dfc.degree_dom_node],
    "coinc": dfc.get_coincidence(),
}


def core_powerset(response: str):
    combos = powerset(baseline_terms())
    defns = [add_lhs(response, combine_features(c)) for c in combos]
    return defns, f"{response}_core_powerset"


def block_powerset(response: str):
    names = list(FEATURE_BLOCKS)
    combos = chain.from_iterable(
        combinations(names, r) for r in range(1, len(names) + 1)
    )
    defns = [
        add_lhs(
            response, combine_features([f for g in combo for f in FEATURE_BLOCKS[g]])
        )
        for combo in combos
    ]
    return defns, f"{response}_block_powerset"
