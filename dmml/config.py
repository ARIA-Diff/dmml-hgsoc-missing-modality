"""YAML configuration with dotted access and recursive overrides."""
import copy
from pathlib import Path

import yaml


class Cfg(dict):
    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) else v

    def to_dict(self):
        return copy.deepcopy(dict(self))


def deep_update(base, new):
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def load_config(config_dir="configs", overrides=None):
    d = Path(config_dir)
    cfg = {}
    for name in ("default.yaml", "paths.yaml"):
        with open(d / name, "r", encoding="utf-8") as f:
            deep_update(cfg, yaml.safe_load(f))
    if overrides:
        deep_update(cfg, overrides)
    return Cfg(cfg)
