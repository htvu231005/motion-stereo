from importlib import import_module

from .lightglue import LightGlue
from .superpoint import SuperPoint
from .utils import match_pair

_optional = {
    "ALIKED": "aliked",
    "DISK": "disk",
    "DoGHardNet": "dog_hardnet",
    "SIFT": "sift",
}

__all__ = ["LightGlue", "SuperPoint", "match_pair", *_optional]


def __getattr__(name):
    if name not in _optional:
        raise AttributeError(name)
    value = getattr(import_module("." + _optional[name], __name__), name)
    globals()[name] = value
    return value
