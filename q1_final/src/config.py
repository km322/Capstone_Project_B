"""Load config/data.json and config/params.json and resolve every path against the q1_final/ folder."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _merge(base, override):
    """Recursively update a copy of base with override."""
    out = dict(base)
    for key, value in override.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def first_existing(candidates):
    """The first candidate path (relative to ROOT) that exists, else the first candidate."""
    paths = [ROOT / c for c in candidates]
    return next((p for p in paths if p.exists()), paths[0])


class Config:
    """Paths and parameters for one build: data.json + params.json, optionally overridden (run.py test)."""

    def __init__(self, data_file=ROOT / "config" / "data.json", params_file=ROOT / "config" / "params.json", overrides=None):
        data = json.loads(Path(data_file).read_text())
        params = json.loads(Path(params_file).read_text())
        if overrides:
            overrides = json.loads(Path(overrides).read_text())
            data = _merge(data, overrides.get("data", {}))
            params = _merge(params, overrides.get("params", {}))
        self.data, self.params = data, params
        self.raw = ROOT / data["raw_dir"]
        self.processed = ROOT / data["processed_dir"]
        self.results = ROOT / data["results_dir"]

    def archive(self, name):
        return first_existing(self.data["archives"][name])

    def table(self, name):
        return first_existing(self.data["tables"][name])

    def out(self, task):
        """results/<task>/, created on demand."""
        path = self.results / task
        path.mkdir(parents=True, exist_ok=True)
        return path
