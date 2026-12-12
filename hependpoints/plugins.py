"""Kit task plugins: kit tasks that live in packages outside the experiment's kit package.

A plugin is a module that adds tasks to a kit. :class:`TaskPlugins` finds plugin modules through an entry-point group
that the experiment names (an installed package declares ``[project.entry-points."<group>"] <name> = "<module>"``)
and, for plugins still inside the experiment's repository, through ``in_tree`` module names (imported when
importable). A plugin from an entry point replaces an in-tree plugin for the tasks both register (the in-tree module
keeps its other tasks), so a task can move to its own package without the kit noticing. Two entry-point plugins
registering the same task are an error. An in-tree name that is not installed (the module or a parent package is
missing) is skipped; any other import error of an in-tree module propagates.

Each plugin module lists its tasks in ``KIT_TASKS`` (tuple of str); everything else a plugin provides (how it
registers tasks, its parameter schemas and capability rules) is the experiment kit's contract.
"""
from __future__ import annotations

import importlib
from importlib import metadata
from types import ModuleType
from typing import Dict, Iterable, List, Optional


class TaskPlugins:
    """Plugin modules of one entry-point ``group`` plus ``in_tree`` module names, resolved once (on first use)."""

    def __init__(self, group: str, in_tree: Iterable[str] = (), *, label: str = "kit"):
        self.group, self.in_tree, self.label = group, tuple(in_tree), label
        self._by_task: Optional[Dict[str, ModuleType]] = None

    def entry_point_modules(self) -> List[ModuleType]:
        try:
            eps = metadata.entry_points(group=self.group)
        except TypeError:                       # Python < 3.10
            eps = metadata.entry_points().get(self.group, ())
        return [ep.load() for ep in sorted(eps, key=lambda ep: ep.name)]

    def in_tree_modules(self) -> List[ModuleType]:
        out = []
        for name in self.in_tree:
            parts = name.split(".")
            absent = {".".join(parts[:k]) for k in range(1, len(parts) + 1)}   # the module and its parent packages
            try:
                out.append(importlib.import_module(name))
            except ModuleNotFoundError as exc:
                if exc.name not in absent:
                    raise                       # the plugin exists but one of its own imports is missing
        return out

    def by_task(self) -> Dict[str, ModuleType]:
        """{task: plugin module}; an entry-point plugin replaces an in-tree plugin for the tasks both register."""
        if self._by_task is None:
            out: Dict[str, ModuleType] = {}
            for module in self.entry_point_modules():
                for task in module.KIT_TASKS:
                    if task in out and out[task] is not module:
                        raise ValueError(f"{self.label}: task {task!r} registered by both {out[task].__name__} and "
                                         f"{module.__name__} (entry points {self.group!r})")
                    out[task] = module
            moved = set(out)
            for module in self.in_tree_modules():
                for task in module.KIT_TASKS:
                    if task not in moved:       # a moved task: its package registers it
                        out[task] = module
            self._by_task = out
        return self._by_task

    def modules(self) -> List[ModuleType]:
        """The plugin modules, each once, in first-task order."""
        seen: List[ModuleType] = []
        for module in self.by_task().values():
            if module not in seen:
                seen.append(module)
        return seen

    def for_task(self, task: str) -> Optional[ModuleType]:
        return self.by_task().get(task)

    def clear(self) -> None:
        """Forget the resolved plugins (the next call imports them again)."""
        self._by_task = None
