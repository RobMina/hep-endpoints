"""Typed parameter admission for an evaluator kit: each task parameter has a type, a unit, a role and a domain.

These are structural input domains, not physics envelopes. Numbers must be JSON numbers (a bool is refused); a
whole-valued float is accepted for an integer, since optimizers often send every number as a float. ``allow_empty``
admits the empty string (a caller's "use the default" convention). Any type other than ``integer`` and ``number`` is a
string; a subclass adds its own types by overriding ``parse`` (see docs/kit.md).

    seed = integer(0, 2 ** 31 - 1, role="stochastic_stream")
    specs = {"events": integer(1), "seed": seed, "mode": enum("fast", "full")}
    p = validate("bench", params, ("events", "seed", "mode"), {"mode": "fast"}, schema=lambda task, names: specs)

Refusals are ``ValueError`` with the message prefix ``<label>: `` (the kit's name, ``Parameter.LABEL`` or the
``label`` argument).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, ClassVar, Dict, Iterable, Optional

NUMERIC = ("integer", "number")


@dataclass(frozen=True)
class Parameter:
    type: str
    unit: str = "1"
    role: str = "execution"
    minimum: float | int | None = None
    maximum: float | int | None = None
    exclusive_minimum: bool = False
    choices: tuple = ()
    allow_empty: bool = False

    LABEL: ClassVar[str] = "kit"   # refusal prefix; a subclass sets its kit's name

    def parse(self, task: str, name: str, value: Any):
        """The admitted value (int for an integer, float for a number, else the string); ValueError otherwise."""
        prefix = f"{self.LABEL}: {task} {name}"
        if self.allow_empty and isinstance(value, str) and value == "":
            return ""
        if self.type in NUMERIC:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{prefix} must be a finite {self.type}, got {value!r}")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"{prefix} must be finite, got {value!r}")
            if self.type == "integer" and isinstance(value, float) and not value.is_integer():
                raise ValueError(f"{prefix} must be a whole number, got {value!r}")
            if self.minimum is not None and (value < self.minimum or
                                             (self.exclusive_minimum and value == self.minimum)):
                op = ">" if self.exclusive_minimum else ">="
                raise ValueError(f"{prefix} must be {op} {self.minimum}, got {value!r}")
            if self.maximum is not None and value > self.maximum:
                raise ValueError(f"{prefix} must be <= {self.maximum}, got {value!r}")
            if self.type == "integer":
                value = int(value)
            else:
                try:
                    value = float(value)
                except OverflowError:
                    raise ValueError(f"{prefix} must be representable as a finite number") from None
        elif not isinstance(value, str):
            raise ValueError(f"{prefix} must be a string, got {value!r}")
        if self.choices and value not in self.choices:
            raise ValueError(f"{prefix} must be one of {list(self.choices)}, got {value!r}")
        return value

    def describe(self) -> dict:
        result = asdict(self)
        result["choices"] = list(self.choices)
        return result


def integer(minimum=0, maximum=None, *, unit="count", role="fidelity", cls=Parameter):
    return cls("integer", unit, role, minimum, maximum)


def number(minimum=None, maximum=None, *, unit="1", role="analysis", positive=False, optional=False, cls=Parameter):
    """A real number; positive=True makes the minimum exclusive, optional=True admits the empty string."""
    return cls("number", unit, role, minimum, maximum, positive, allow_empty=optional)


def enum(*choices, role="scenario", cls=Parameter):
    return cls("string", role=role, choices=choices)


Schema = Callable[[str, Iterable[str]], Dict[str, Parameter]]


def validate(task: str, params: dict, names, defaults: Optional[dict] = None, *, schema: Schema,
             label: str = "kit") -> dict:
    """Fill defaults and admit every parameter of `task` through `schema(task, names)`.

    `params` may carry a ``task`` key, which must name `task`. Extra or missing parameters are refused before the
    schema is consulted. Returns {name: admitted value} for every name, in the order of `names`."""
    if not isinstance(params, dict) or any(not isinstance(k, str) for k in params):
        raise ValueError(f"{label}: params must be an object with string keys")
    defaults = defaults or {}
    extra = sorted(set(params) - set(names) - {"task"})
    missing = sorted(set(names) - set(params) - set(defaults))
    if extra or missing:
        raise ValueError(f"{label}: task {task!r} takes {list(names)}; extra {extra}, missing {missing}")
    if "task" in params and params["task"] != task:
        raise ValueError(f"{label}: expected task {task!r}")
    specs = schema(task, names)
    return {key: specs[key].parse(task, key, params.get(key, defaults.get(key))) for key in names}
