"""League facts (nhrl.yaml), optional per-robot specs (robots.yaml) and runtime settings."""
from __future__ import annotations

import fnmatch
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

DATA_DIR = Path(__file__).parent / "data"


@lru_cache(maxsize=1)
def league() -> dict[str, Any]:
    """The league facts in data/nhrl.yaml: weight classes, cages, cameras, priors."""
    with open(DATA_DIR / "nhrl.yaml", "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def class_limit_kg(weight_class: int) -> float:
    """Weight limit in kg of a class given in lb."""
    return float(league()["weight_classes"][int(weight_class)]["limit_kg"])


def cage_spec(cage_id: int | str | None = None, weight_class: int | None = None) -> dict[str, Any]:
    """Cage block for a fight. Weight class decides (NHRL adds cages over time, e.g. Cage 7 in 2026);
    the cage number is only used when the weight class is unknown."""
    cages = league()["cages"]
    if weight_class is not None and int(weight_class) in (3, 12, 30):
        return cages["small"] if int(weight_class) == 3 else cages["large"]
    num = int(str(cage_id).lower().replace("cage", "").replace("_", "").strip())
    for spec in cages.values():
        if num in spec["ids"]:
            return spec
    raise KeyError(f"unknown cage {cage_id!r}")


def camera_role(camera: str) -> str:
    """Classify a BrettZone camera name as 'fixed', 'audio_only' or 'ignore'.

    Names look like 'Cage-6-Overhead-High', 'Cage-1-NE-High', 'MobileCam-2', 'Program-Feed'.
    """
    cams = league()["cameras"]
    name = camera
    parts = camera.split("-")
    if len(parts) > 2 and parts[0].lower() == "cage" and parts[1].isdigit():
        name = "-".join(parts[2:])
    low = name.lower()
    for pat in cams["ignore"]:
        if fnmatch.fnmatch(low, pat.lower()):
            return "ignore"
    if any(low == p.lower() for p in cams["audio_only"]):
        return "audio_only"
    if any(low == p.lower() for p in cams["fixed"]):
        return "fixed"
    return "ignore"


def short_camera_name(camera: str) -> str:
    """Camera name without its cage: "Cage-2-Overhead-High" to "Overhead-High"."""
    parts = camera.split("-")
    if len(parts) > 2 and parts[0].lower() == "cage" and parts[1].isdigit():
        return "-".join(parts[2:])
    return camera


def event_key(tournament_id: str, cage: str) -> str:
    """Calibrations are shared by every fight in the same cage at the same event."""
    base = tournament_id
    for suf in ("_3lb", "_12lb", "_30lb", "_fs"):
        if base.endswith(suf):
            base = base[: -len(suf)]
    return f"{base}_cage{cage}"


@dataclass
class RobotSpec:
    """Optional known facts about a robot. Anything left as None falls back to priors."""
    name: str
    mass_kg: float | None = None
    mass_sd_kg: float | None = None
    weapon_type: str | None = None        # e.g. "vertical", "horizontal", "drum", "undercutter", "none"
    weapon_moi_kgm2: float | None = None
    weapon_moi_sd_kgm2: float | None = None
    weapon_teeth: int | None = None
    yaw_inertia_kgm2: float | None = None
    bonus: str | None = None              # "walker", "ntl", or None


def load_robot_specs(path: str | os.PathLike | None = None) -> dict[str, RobotSpec]:
    """Read robots.yaml (keys are BrettZone clean names, e.g. 'gummyshark')."""
    if path is None:
        path = os.environ.get("ROBORCV_ROBOTS", "robots.yaml")
    p = Path(path)
    if not p.exists():
        return {}
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    out: dict[str, RobotSpec] = {}
    for key, vals in raw.items():
        vals = vals or {}
        out[str(key).lower()] = RobotSpec(name=str(key).lower(), **vals)
    return out


@dataclass
class Settings:
    """Runtime settings. Paths default to ./roborcv_data next to where the CLI runs."""
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("ROBORCV_DATA", "roborcv_data")))
    api_base: str = "https://brettzone.nhrl.io/brettZone/api.php"
    api_key: str = "roborcv"              # BrettZone asks clients to identify themselves; any value works
    n_draws: int = 2000                   # Monte Carlo draws per quantity
    coarse_quality: str = "proxy720"      # full-fight pass
    fine_quality: str = "s3path"          # hit windows (4K original, true timestamps)
    hit_window_s: float = 0.6      # frames kept around a hit: a contact of up to 0.35 s plus 0.2 s each side
    # weapon falls inside contacts become hit candidates (pipeline.heard_candidates); 0 turns it off
    heard_candidates: bool = field(default_factory=lambda: os.environ.get("ROBORCV_HEARD_CANDIDATES", "1") != "0")
    keep_video: bool = False              # never keep video unless explicitly asked
    min_free_gb: float = 2.0              # refuse to start a temp download below this much free disk
    seed: int = 12345

    @property
    def db_path(self) -> Path:
        """The SQLite results."""
        return self.data_dir / "roborcv.sqlite"

    @property
    def cache_dir(self) -> Path:
        """Saved API answers."""
        return self.data_dir / "api_cache"

    @property
    def calib_dir(self) -> Path:
        """Calibrations made on this computer."""
        return self.data_dir / "calibrations"

    @property
    def tracks_dir(self) -> Path:
        """Saved tracks, one file per fight and camera."""
        return self.data_dir / "tracks"

    def ensure_dirs(self) -> None:
        """Make the data folders that are missing."""
        for d in (self.data_dir, self.cache_dir, self.calib_dir, self.tracks_dir, self.data_dir / "figures"):
            d.mkdir(parents=True, exist_ok=True)
