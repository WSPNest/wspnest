"""Pytest collection isolation for sibling WSPNest task modules.

Each task under `tasks/<id>/` contains sibling helper modules with common names
(`taskdata`, `build_data`, `baselines`, `interp_tools`, `generate`, `score`, etc.).
Clearing those un-namespaced entries from `sys.modules` immediately before each
test module is imported prevents cross-task import collisions when running `pytest tests/`.
"""
import sys
import pytest

_TASK_LOCAL_MODULES = (
    "taskdata",
    "build_data",
    "baselines",
    "interp_tools",
    "generate",
    "score",
    "selfcheck",
    "fault_utils",
    "edit_ops",
    "lora_utils",
    "merging",
    "quant_utils",
    "carving_utils",
    "carving",
    "twin_utils",
    "diff_ops",
    "implant_methods",
    "transfer_methods",
    "load_target",
    "load_twins",
    "physics_world",
    "jepa_model",
    "jepa_edit",
    "train_jepa",
    "repair_utils",
    "saac_utils",
    "epistasis_ops",
)


def _clear_task_modules():
    for name in _TASK_LOCAL_MODULES:
        sys.modules.pop(name, None)
    sys.path[:] = [p for p in sys.path if "/tasks/" not in p.replace("\\", "/")]


class _IsolatedModule(pytest.Module):
    def collect(self):
        _clear_task_modules()
        try:
            return super().collect()
        finally:
            _clear_task_modules()


def pytest_pycollect_makemodule(module_path, parent):
    return _IsolatedModule.from_parent(parent, path=module_path)


def pytest_runtest_setup(item):
    # Some tests dynamically load sibling task modules inside test bodies.
    _clear_task_modules()
