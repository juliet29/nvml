import json
import subprocess
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from enum import Enum
from hashlib import sha1
from pathlib import Path
from typing import Any

import pyprojroot
from proquint import uint2quint
from utils4plans.io import write_json

# TODO: may go into utils4plans later

HASHED_FLOAT_PRECISION = 10


def current_provenance() -> dict:
    def git(*args: str) -> str:
        repo_root = pyprojroot.find_root(pyprojroot.has_dir(".git"))

        done = subprocess.run(
            ["git", "-C", str(repo_root), *args], capture_output=True, text=True
        )
        return done.stdout.strip()

    return {
        "git_rev": git("rev-parse", "HEAD") or None,
        "dirty": bool(git("status", "--porcelain")),
        "written_at": datetime.now(timezone.utc).isoformat(),
    }


def digest_of(recipe: dict) -> str:
    canonical = json.dumps(recipe, sort_keys=True, separators=(",", ":"))
    head = sha1(canonical.encode()).digest()[:4]
    return uint2quint(int.from_bytes(head, "big"))


def write_spec(out_path: Path, spec: "DigestibleSpec", provenance: dict | None = None):
    prov = provenance if provenance is not None else current_provenance()
    doc = {"digest": spec.digest, "recipe": spec.recipe, "provenance": prov}

    p = out_path.with_suffix(".spec.json")
    write_json(doc, p)


def serialize_value(val: Any) -> Any:
    if hasattr(val, "digest"):
        return val.digest
    if hasattr(
        val, "recipe"
    ):  # inline sub-spec (e.g. RegimeFilterSpec), no artifact, but with DigestibleSpec they ALL have recipes?
        return val.recipe

    if isinstance(val, Enum):
        return val.name
    if isinstance(val, float):
        return round(val, HASHED_FLOAT_PRECISION)
    return val


# RegimeSpec -> != DigestibleSpec


@dataclass(frozen=True)
class DigestibleSpec:
    @property
    def recipe(self) -> dict[str, Any]:
        return {
            f.name: serialize_value(value)
            for f in fields(self)
            if (value := getattr(self, f.name)) is not None
        }

    @property
    def digest(self) -> str:
        return digest_of(self.recipe)

    def write_spec(
        self,
        out_path: Path,
        provenance: dict | None = None,
    ):
        write_spec(out_path, self, provenance)
