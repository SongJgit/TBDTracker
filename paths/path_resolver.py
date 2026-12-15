"""Resolve "${KEY}" placeholders in dataset/eval configs from a central paths
file.

Usage:
    from paths.path_resolver import resolve_paths
    cfg = yaml.safe_load(open('configs/data_cfg/soccernet.yaml'))
    resolve_paths(cfg)   # mutates cfg in place, expanding ${KEY} placeholders

Placeholders refer to keys in `paths/paths.yaml` (this directory). Two special
placeholders are always available:
    ${PROJECT_ROOT}  -> repository root (parent of the paths/ folder). Override
                        with the PROJECT_ROOT environment variable.
    ${COMMON_ROOT}   -> see paths.yaml.

paths.yaml defines two roots per dataset:
    ORIGIN_DATAROOT_<DS>  -> original (ground-truth) dataset   -> data_cfg DATASET_ROOT / eval_cfg data_root
    DET_DATAROOT_<DS> -> detection results root -> data_cfg RESULTS_DETECTED / scripts SAVE_DIR & DETECTED_FOLDER

Environment variables take precedence over the paths file, so you can override any
key (including PROJECT_ROOT / COMMON_ROOT / ORIGIN_DATAROOT_* / DET_DATAROOT_*) via
the shell, e.g.
    export DET_DATAROOT_DANCE=/data2/results_detected/dance
"""

import os
from pathlib import Path

import yaml

# paths/ -> parent.parent is the repository root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

_PATHS_YAML = Path(__file__).parent / 'paths.yaml'

_PLACEHOLDER = __import__('re').compile(r'\$\{([^}]+)\}')


def _load_paths():
    with open(_PATHS_YAML, 'r', encoding='utf-8') as f:
        paths = yaml.safe_load(f) or {}
    # special-case PROJECT_ROOT (env override, else resolved location)
    paths['PROJECT_ROOT'] = os.environ.get('PROJECT_ROOT', str(PROJECT_ROOT))
    # environment variables override file values
    for key in list(paths.keys()):
        env = os.environ.get(key)
        if env:
            paths[key] = env
    return paths


def _expand(value, paths, _seen=None):
    if isinstance(value, str):

        def repl(m):
            key = m.group(1)
            if key not in paths:
                return m.group(0)  # leave unknown placeholders untouched
            return _expand(paths[key], paths, _seen)

        # iterate in case a value references another placeholder
        for _ in range(10):
            new = _PLACEHOLDER.sub(repl, value)
            if new == value:
                break
            value = new
        return value
    if isinstance(value, dict):
        return {k: _expand(v, paths, _seen) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, paths, _seen) for v in value]
    return value


def resolve_paths(cfg):
    """Expand "${KEY}" placeholders in-place using `paths/paths.yaml`."""
    paths = _load_paths()
    resolved = _expand(cfg, paths)
    cfg.clear()
    cfg.update(resolved)
    return cfg


def load_paths() -> dict[str, str]:
    """Return the full paths.yaml mapping with all "${KEY}" placeholders
    expanded to concrete paths.

    Useful for code that needs a central path (e.g. tracker/utils/__init__.py exporting project directories).
    """
    from typing import cast

    paths = _load_paths()
    expanded = cast('dict[str, object]', _expand(paths, paths))
    return {k: str(v) for k, v in expanded.items()}


# Project directory constants, loaded once from paths/paths.yaml.
# Import these directly instead of the (now removed) tracker.utils constants, e.g.
#   from paths.path_resolver import TRACKED_RESULTS_ROOT, DATA_CFG_ROOT
_paths = load_paths()
TRACKER_CFG_ROOT = _paths['TRACKER_CFG_ROOT']
EVAL_CFG_ROOT = _paths['EVAL_CFG_ROOT']
DATA_CFG_ROOT = _paths['DATA_CFG_ROOT']
TRACKED_RESULTS_ROOT = _paths['TRACKED_ROOT']
# DETECTED_RESULTS_ROOT is the SAME as DETECTIONS_ROOT (kept as a separate
# historical name for callers like track.py).
DETECTED_RESULTS_ROOT = _paths['DETECTIONS_ROOT']
