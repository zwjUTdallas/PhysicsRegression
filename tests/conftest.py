"""Shared pytest fixtures and helpers.

Some modules (e.g. ``symbolicregression.envs.utils`` and
``symbolicregression.envs.operators``) are pure-Python and trivially testable,
but their package ``__init__`` eagerly imports the full environment stack
(torch, sympytorch, ...). To unit-test those modules without pulling in the
heavy optional dependencies, we load them directly from their file path,
bypassing the package ``__init__``.
"""

import importlib.util
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Make ``import symbolicregression...`` resolve against the repo checkout.
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def load_module_from_path(module_name, relative_path):
    """Load a module directly from its file, bypassing package imports.

    Parameters
    ----------
    module_name : str
        Name to register the loaded module under in ``sys.modules``.
    relative_path : str
        Path to the ``.py`` file, relative to the repository root.
    """
    file_path = os.path.join(REPO_ROOT, relative_path)
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
