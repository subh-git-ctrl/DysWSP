"""Shared helpers for experiment scripts."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from irloop.config import get_config      # noqa: E402
from irloop.lm import LM                  # noqa: E402
from irloop.model import TinyGPT          # noqa: E402
from irloop.world import make_world       # noqa: E402


def load(cfg=None):
    cfg = cfg or get_config()
    model, tok, meta = TinyGPT.load(os.path.join(cfg.results, "models", "testbed.pt"))
    return cfg, LM(model, tok), make_world(seed=cfg.world_seed), meta


class NpEnc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.bool_):
            return bool(o)
        return super().default(o)


def save(cfg, name, obj):
    path = os.path.join(cfg.results, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, cls=NpEnc, allow_nan=True)
    return path


def read(cfg, name):
    with open(os.path.join(cfg.results, name)) as f:
        return json.load(f)
