"""Config loading, array storage with JSON metadata, and run logging."""
from __future__ import annotations

import datetime as _dt
import json
import platform
import socket
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_jsonable)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def environment_info() -> dict:
    info = {
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "argv": sys.argv,
        "numpy": np.__version__,
    }
    for mod in ("scipy", "numba", "sklearn", "torch", "torchvision", "pycocotools", "matplotlib"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    return info


def save_arrays(path, meta: dict | None = None, **arrays):
    """Save arrays to ``path`` (.npz, compressed) and metadata to ``path``.json."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    write_json(path.with_suffix(path.suffix + ".json"),
               {"arrays": {k: [list(np.shape(v)), str(np.asarray(v).dtype)] for k, v in arrays.items()},
                "meta": meta or {}, "env": environment_info()})


def load_arrays(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def run_dir(experiment: str, tag: str | None = None) -> Path:
    tag = tag or _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    d = ROOT / "results" / experiment / tag
    d.mkdir(parents=True, exist_ok=True)
    return d
