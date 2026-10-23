import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, CODE_ROOT)

import pandas as pd  # noqa: E402

from dmml.config import load_config  # noqa: E402
from dmml.utils import ensure_dir  # noqa: E402


def parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config-dir", default=os.path.join(CODE_ROOT, "configs"))
    return p


def cfg_from(args, overrides=None):
    cfg = load_config(args.config_dir, overrides)
    if cfg["root"] == ".":                       # a relative root is the code directory, whatever the working directory
        cfg["root"] = CODE_ROOT
    cfg["raw"] = {k: os.path.join(cfg["root"], v) for k, v in cfg["raw"].items()}
    return cfg


def manifest_path(cfg, cohort):
    return os.path.join(cfg.root, cfg.manifests, f"{cohort}.csv")


def read_manifest(cfg, cohort):
    return pd.read_csv(manifest_path(cfg, cohort))


def out_dir(cfg, *parts):
    return str(ensure_dir(os.path.join(cfg.root, cfg.outputs, *parts)))
