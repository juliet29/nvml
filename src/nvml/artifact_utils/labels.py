import re

from nvml.df_names import dfc

partial_replacements = {
    "avg": "avg.",
    "num": "num.",
    "len": "len.",
    "max": "max.",
    "dom": "dominant",
}


def general_relabel(s: str):
    tokens = [partial_replacements.get(t, t) for t in s.split("_")]
    return " ".join(tokens).capitalize()


corrections = {
    dfc.n_components: "Num. connected components",
    "sm": "Subgraph matching",
    "wl": "Weisfeiler-Lehman",
}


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
