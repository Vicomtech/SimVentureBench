"""Every module of the package imports, and the package itself imports light.

Every module: runners no test drives still fail here, not on a reader's first run. In an
install without every group, a module may fail only for want of a group's module.
"""

from __future__ import annotations

import importlib
import pkgutil
import subprocess
import sys
import unittest

import simventurebench
from install_groups import GROUPS, installed

#: Libraries the core of the package must not load: each belongs to an install group, and
#: torch, do-mpc and matplotlib take seconds to import.
HEAVY = ("torch", "do_mpc", "casadi", "stable_baselines3", "gymnasium", "agno", "openai", "anthropic",
         "matplotlib", "seaborn", "statsmodels")
#: The library layer: what a user of svb imports.
LIBRARY = ("simventurebench", "simventurebench.baselines", "simventurebench.comparison")


class TestImports(unittest.TestCase):

    def test_every_module_imports(self):
        group_modules = {module for modules in GROUPS.values() for module in modules}
        complete = installed(*GROUPS)
        for module in pkgutil.walk_packages(simventurebench.__path__, "simventurebench."):
            if module.name.endswith("__main__"):  # runs the command line on import
                continue
            with self.subTest(module=module.name):
                try:
                    importlib.import_module(module.name)
                except ModuleNotFoundError as missing:
                    if complete or (missing.name or "").split(".")[0] not in group_modules:
                        raise
                    self.skipTest(f"{module.name} needs {missing.name}, from an install group")

    def test_the_library_loads_no_heavy_library(self):
        script = (f"import sys\nfor name in {LIBRARY!r}: __import__(name)\n"
                  f"print(' '.join(m for m in {HEAVY!r} if m in sys.modules))")
        loaded = subprocess.run([sys.executable, "-W", "ignore", "-c", script], capture_output=True, text=True,
                                check=True).stdout.split()
        self.assertEqual(loaded, [])


if __name__ == "__main__":
    unittest.main()
