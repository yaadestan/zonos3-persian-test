"""Stand-ins for the CUDA compiler packages that ``zonos3``'s codec modules import but only use on an H100."""

from __future__ import annotations

import functools
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import types

PACKAGES = ("cutlass", "quack", "flash_attn")


class _AnyType(type):
    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Any

    def __getitem__(cls, key):
        return cls

    def __or__(cls, other):
        return cls

    __ror__ = __or__


class _Any(metaclass=_AnyType):
    """Any name of a stubbed package: an annotation, a base class or a decorator."""

    def __new__(cls, *args, **kwargs):
        if cls is not _Any:
            return object.__new__(cls)
        return args[0] if len(args) == 1 and not kwargs and callable(args[0]) else _Any


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in PACKAGES:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        module = types.ModuleType(spec.name)

        def missing(name):
            if name.startswith("__"):
                raise AttributeError(name)
            return functools.cache if name == "jit_cache" else _Any

        module.__getattr__ = missing
        return module

    def exec_module(self, module):
        pass


def install() -> None:
    if importlib.util.find_spec("cutlass") is None:
        sys.meta_path.append(_Finder())
