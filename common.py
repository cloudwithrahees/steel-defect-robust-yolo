"""Shared constants and small helpers for the NEU-DET pipeline."""
import json
from pathlib import Path

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

# Tolerant mapping of class-name spellings found in NEU-DET XMLs / filenames.
_ALIASES = {
    "crazing": "crazing", "cr": "crazing",
    "inclusion": "inclusion", "in": "inclusion",
    "patches": "patches", "pa": "patches",
    "pitted_surface": "pitted_surface", "pittedsurface": "pitted_surface", "ps": "pitted_surface",
    "rolled-in_scale": "rolled-in_scale", "rolled_in_scale": "rolled-in_scale",
    "rolledinscale": "rolled-in_scale", "rs": "rolled-in_scale",
    "scratches": "scratches", "scratch": "scratches", "sc": "scratches",
}


def norm_class(name: str):
    key = name.strip().lower().replace(" ", "_")
    if key in _ALIASES:
        return _ALIASES[key]
    key2 = key.replace("-", "_")
    if key2 in _ALIASES:
        return _ALIASES[key2]
    key3 = key2.replace("_", "")
    return _ALIASES.get(key3)


def class_from_stem(stem: str):
    """NEU-DET file stems look like 'crazing_12' or 'rolled-in_scale_7'."""
    base = stem.rsplit("_", 1)[0] if stem.rsplit("_", 1)[-1].isdigit() else stem
    return norm_class(base)



def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(path):
    with open(path) as f:
        return json.load(f)
