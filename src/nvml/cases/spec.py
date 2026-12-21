import json
from pathlib import Path
from typing import NamedTuple, cast

from plyze.qoi.xarray_helpers import CardinalNameLiteral

from nvml.cases.case_config import Heights


class Spec(NamedTuple):
    recipe: dict
    n_succeeded: int
    digest: str

    @property
    def orientation(self) -> CardinalNameLiteral:
        return cast(CardinalNameLiteral, self.recipe["goal_direction"].upper())

    @property
    def heights(self) -> Heights:
        room = self.recipe["room_height"]
        return Heights(
            room,
            window=room * self.recipe["window_height_factor"],
            door=room * self.recipe["door_height_factor"],
        )


def read_spec(source_dir: Path, spec_file_name: str) -> Spec | None:
    spec_path = source_dir / spec_file_name
    if not spec_path.exists():
        return None
    raw = json.loads(spec_path.read_text())
    return Spec(raw["recipe"], raw["n_succeeded"], raw["digest"])
