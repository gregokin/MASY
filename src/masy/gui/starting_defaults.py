"""Complete, editable starting inputs. These functions never execute a model."""
from __future__ import annotations

import json
from pathlib import Path

from .documents import GuiError, files_checked, parse


def _data(name):
    # Load a fresh value for each caller; no shared mutable template objects.
    return json.loads((Path(__file__).parent / "data" / name).read_text(encoding="utf-8"))


def soil_profiles():
    return {"profiles": [{"id": "jorn", "label": "Jornada"}, {"id": "moab", "label": "Moab"}]}


def soil_defaults(preset="jorn"):
    profiles = _data("starter_soils.json")
    if not isinstance(preset, str) or preset not in profiles:
        raise GuiError("soil_preset", "Choose Jornada or Moab.")
    return profiles[preset]


def model_defaults():
    return _data("starter_model.json")


def plant_defaults(geometry, seed):
    catalog = _data("starter_species.json")
    population = {
        "schema": "leaf.generation_config", "schema_version": 1,
        "domain": {"nx": geometry["nx"], "ny": geometry["ny"],
                   "dx_m": geometry["dx_m"], "dy_m": geometry["dy_m"],
                   "periodic": [(value.get("kind") if isinstance(value, dict) else value) == "periodic"
                                for value in (geometry["boundary_x"], geometry["boundary_y"])]},
        "seed": seed, "overlap": "allowed", "cover_definition": "per_species_union",
        "cover_tolerance": 0.005, "cover_subsamples": 4, "max_iterations": 12,
        "limits": {"max_plants": 10000, "max_attempts": 50000,
                   "max_cover_cells": 4000000, "max_cover_bytes": 8000000,
                   "max_working_bytes": 1048576},
        "time_days": 0.0,
        "species": {
            "BOER": {"target_cover": 0.05, "diameter_mean_m": 0.1,
                     "diameter_std_m": 0.02,
                     "initial_age_days": {"distribution": "uniform_to_life_expectancy"}},
            "PROGLA": {"target_cover": 0.10, "diameter_mean_m": 1.0,
                       "diameter_std_m": 0.1,
                       "initial_age_days": {"distribution": "uniform_to_life_expectancy"}},
        },
        "edge_buffer": {"enabled": False, "distance_m": 0.0},
    }
    return {"species_catalog": catalog, "population": population}


def apply_soil_preset(files, preset, max_bytes):
    import yaml
    files = dict(files_checked(files, max_bytes))
    water = parse(files.get("water.yaml", "{}\n"), "water.yaml", max_bytes)
    water.update(soil_defaults(preset))
    files["water.yaml"] = yaml.safe_dump(water, sort_keys=False, allow_unicode=True)
    return {"files": files_checked(files, max_bytes)}
