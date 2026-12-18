"""Skip the tests whose install group is missing, so a core install runs the core tests cleanly.

    from install_groups import needs, require

    require("llm")                 # at the top of a module that needs a group throughout

    @needs("mpc")                  # on a test or a test class
    def test_mpc_...(self): ...
"""
from __future__ import annotations

import importlib.util
import unittest
from typing import Callable

#: The modules of each install group in pyproject.toml.
GROUPS: dict[str, tuple[str, ...]] = {
    "mpc": ("do_mpc", "casadi"),
    "rl": ("torch", "stable_baselines3", "gymnasium"),
    "llm": ("agno", "openai", "anthropic", "httpx", "pydantic", "dotenv"),
    "paper": ("matplotlib", "seaborn", "statsmodels"),
}


def installed(*groups: str) -> bool:
    """True when every module of every named group can be imported."""
    return all(importlib.util.find_spec(module) is not None for group in groups for module in GROUPS[group])


def _reason(groups: tuple[str, ...]) -> str:
    return f"needs the {' and '.join(groups)} install group{'s' if len(groups) > 1 else ''}"


def require(*groups: str) -> None:
    """Skip the calling test module unless the groups are installed; call it before their imports."""
    if not installed(*groups):
        raise unittest.SkipTest(_reason(groups))


def needs(*groups: str) -> Callable:
    """Skip a test or a test class unless the groups are installed."""
    return unittest.skipUnless(installed(*groups), _reason(groups))
