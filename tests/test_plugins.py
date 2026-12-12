"""Task plugins from an entry-point group and from in-tree module names."""
import sys
import types

import pytest

from hependpoints import plugins


class FakeEntryPoint:
    def __init__(self, name, module):
        self.name, self.module = name, module

    def load(self):
        return self.module


def _module(name, tasks):
    m = types.ModuleType(name)
    m.KIT_TASKS = tuple(tasks)
    return m


@pytest.fixture
def entry_points(monkeypatch):
    groups = {}

    def fake(group=None):
        return groups.get(group, [])
    monkeypatch.setattr(plugins.metadata, "entry_points", fake)
    return groups


def test_entry_point_plugins_are_found(entry_points):
    a, b = _module("pkg_a.kit", ["alpha", "beta"]), _module("pkg_b.kit", ["gamma"])
    entry_points["exp.kit_tasks"] = [FakeEntryPoint("b", b), FakeEntryPoint("a", a)]
    p = plugins.TaskPlugins("exp.kit_tasks")
    assert p.by_task() == {"alpha": a, "beta": a, "gamma": b}         # entry points in name order
    assert p.modules() == [a, b] and p.for_task("gamma") is b and p.for_task("delta") is None
    assert plugins.TaskPlugins("other.group").by_task() == {}


def test_an_entry_point_replaces_the_in_tree_plugin(entry_points, monkeypatch):
    old = _module("exp_in_tree_kit", ["alpha"])
    monkeypatch.setitem(sys.modules, "exp_in_tree_kit", old)
    p = plugins.TaskPlugins("exp.kit_tasks", in_tree=("exp_in_tree_kit", "not_importable_kit_module"))
    assert p.by_task() == {"alpha": old}                              # unimportable in-tree names are skipped
    moved = _module("pkg.kit", ["alpha"])
    entry_points["exp.kit_tasks"] = [FakeEntryPoint("moved", moved)]
    assert p.for_task("alpha") is old                                 # resolved once
    p.clear()
    assert p.for_task("alpha") is moved


def test_two_entry_points_for_one_task_are_refused(entry_points):
    entry_points["exp.kit_tasks"] = [FakeEntryPoint("a", _module("a.kit", ["alpha"])),
                                     FakeEntryPoint("b", _module("b.kit", ["alpha"]))]
    with pytest.raises(ValueError, match="registered by both a.kit and b.kit"):
        plugins.TaskPlugins("exp.kit_tasks", label="mykit").by_task()


def test_an_entry_point_takes_only_the_tasks_it_registers(entry_points, monkeypatch):
    old = _module("exp_in_tree_two", ["alpha", "beta"])
    monkeypatch.setitem(sys.modules, "exp_in_tree_two", old)
    moved = _module("pkg.kit", ["alpha"])
    entry_points["exp.kit_tasks"] = [FakeEntryPoint("moved", moved)]
    p = plugins.TaskPlugins("exp.kit_tasks", in_tree=("exp_in_tree_two",))
    assert p.by_task() == {"alpha": moved, "beta": old}
    assert p.modules() == [moved, old]


def test_in_tree_import_errors(entry_points, monkeypatch, tmp_path):
    pkg = tmp_path / "exp_plugin_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "broken.py").write_text("import exp_dependency_that_is_not_installed\nKIT_TASKS = ('x',)\n")
    (pkg / "failing.py").write_text("raise ImportError('half-installed plugin')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in ("exp_plugin_pkg.absent", "exp_missing_parent.kit"):             # not installed: skipped
        assert plugins.TaskPlugins("exp.kit_tasks", in_tree=(name,)).by_task() == {}
    with pytest.raises(ModuleNotFoundError, match="exp_dependency_that_is_not_installed"):
        plugins.TaskPlugins("exp.kit_tasks", in_tree=("exp_plugin_pkg.broken",)).by_task()
    with pytest.raises(ImportError, match="half-installed plugin"):
        plugins.TaskPlugins("exp.kit_tasks", in_tree=("exp_plugin_pkg.failing",)).by_task()
