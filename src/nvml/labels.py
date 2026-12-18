import re

from nvml.df_names import dfc

DISPLAY_NAMES = {
    "intake": "Intake",
    "interzonal_ratio": "Interzonal ratio",
    "uniformity_index": "Uniformity index",
    "area": "Area",
    "num_rooms": "Number of rooms",
    "avg_edges_per_node": "Average edges per node",
    "max_degree": "Max degree",
    "max_degree_capped": "Max degree",
    "num_paths": "Number of paths",
    "avg_path_length": "Average path length",
    "len_shortest_path": "Shortest path length",
    "degree_dom_node": "Dominant node degree",
    "windward": "Windward",
    "leeward": "Leeward",
    "side": "Side",
    "cluster": "Cluster",
    "wind_speed": "Wind speed",
    "t_out": "Outdoor temperature",
    "wind_direction": "Wind direction",
}

partial_replacements = {
    "avg": "avg.",
    "num": "num.",
    "len": "len.",
    "dom": "dominant",
}


def general_relabel(s: str):
    tokens = [partial_replacements.get(t, t) for t in s.split("_")]
    return " ".join(tokens).capitalize()


corrections = {dfc.n_components: "Num. connected components"}


def label(name: str) -> str:
    if name in corrections:
        return corrections[name]
    return general_relabel(name)
    # if name.startswith("components_"):
    #     return f"PC {int(name[3:]) + 1}"
    # spaced = name.replace("_", " ").strip()
    # return spaced[:1].upper() + spaced[1:]


def pretty_term(term: str) -> str:
    if term == "Intercept":
        return term

    standardized = re.fullmatch(r"standardize\((\w+)\)", term)
    if standardized:
        return label(standardized.group(1))

    area_scaled = re.fullmatch(r"I\((\w+)\s*/\s*(\d+)\)", term)
    if area_scaled:
        return f"{label(area_scaled.group(1))} (per {area_scaled.group(2)})"

    categorical = re.fullmatch(r"C\((\w+)\)\[T\.(.+)\]", term)
    if categorical:
        return f"{label(categorical.group(1))} = {categorical.group(2)}"

    boolean = re.fullmatch(r"(\w+)\[T\.(?:True|\w+)\]", term)
    if boolean:
        return label(boolean.group(1))

    return label(term)


def relabel(names: list[str]) -> list[str]:
    return [label(n) for n in names]
