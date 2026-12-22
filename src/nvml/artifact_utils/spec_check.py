import json
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from nvml.artifact_utils.provenance_mechanics import DigestibleSpec

SPEC_SUFFIX = ".spec.json"


class SpecMismatchError(Exception):
    pass


def recipe_diff(expected: dict, found: dict, indent: str = "    ") -> str:
    lines = []
    for key in sorted(set(expected) | set(found)):
        want = expected.get(key, "<absent>")
        got = found.get(key, "<absent>")
        if want == got:
            continue
        if isinstance(want, dict) and isinstance(got, dict):
            lines.append(f"{indent}{key}:")
            lines.append(recipe_diff(want, got, indent + "  "))
        else:
            lines.append(f"{indent}{key}: expected {want!r} != found {got!r}")
    return "\n".join(lines)


@dataclass(frozen=True)
class RecordedSpec:
    name: str
    digest: str
    recipe: dict

    @classmethod
    def from_spec_path(cls, spec_path: Path) -> Self:
        doc = json.loads(spec_path.read_text())
        return cls(spec_path.name, doc.get("digest", ""), doc.get("recipe", {}))

    def diff_from(self, expected: DigestibleSpec) -> str:
        return recipe_diff(expected.recipe, self.recipe)


def same_stem_specs(artifact_path: Path) -> list[RecordedSpec]:
    directory = artifact_path.parent
    if not directory.exists():
        return []
    stem = artifact_path.name.rsplit("_", 1)[0]

    def has_matching_stem(spec_path: Path) -> bool:
        artifact_name = spec_path.name[: -len(SPEC_SUFFIX)]
        return artifact_name.rsplit("_", 1)[0] == stem

    return [
        RecordedSpec.from_spec_path(p)
        for p in sorted(directory.glob(f"*{SPEC_SUFFIX}"))
        if has_matching_stem(p)
    ]


def require_spec_match(artifact_path: Path, expected: DigestibleSpec) -> Path:
    spec_path = artifact_path.with_suffix(SPEC_SUFFIX)

    if artifact_path.exists():
        if not spec_path.exists():
            return artifact_path
        recorded = RecordedSpec.from_spec_path(spec_path)
        if recorded.digest == expected.digest:
            return artifact_path
        raise SpecMismatchError(
            "artifact exists but its recorded spec does not match the expected spec:\n"
            f"  path:            {artifact_path}\n"
            f"  expected digest: {expected.digest}\n"
            f"  found digest:    {recorded.digest}\n"
            "  recipe diff (expected vs found):\n"
            f"{recorded.diff_from(expected)}"
        )

    header = (
        "expected artifact not found (spec drift?):\n"
        f"  path:            {artifact_path}\n"
        f"  expected digest: {expected.digest}"
    )
    drifted = same_stem_specs(artifact_path)
    if not drifted:
        raise SpecMismatchError(
            f"{header}\n"
            f"  no artifact with this stem in {artifact_path.parent} "
            "— the dependency was never generated."
        )

    def render(sibling: RecordedSpec) -> str:
        return (
            f"    - {sibling.name}  digest={sibling.digest}\n"
            "      recipe diff (expected vs found):\n"
            f"{sibling.diff_from(expected)}"
        )

    drift_report = "\n".join(render(s) for s in drifted)
    raise SpecMismatchError(
        f"{header}\n"
        f"  {len(drifted)} artifact(s) with this stem exist under a different digest:\n"
        f"{drift_report}"
    )
