"""Typed parameter admission (hependpoints.parameters)."""
import pytest

from hependpoints import parameters as P

SPECS = {"events": P.integer(1, 1000), "scale": P.number(0, 2, positive=True), "mode": P.enum("fast", "full"),
         "knob": P.number(0, optional=True), "seed": P.integer(0, 2 ** 31 - 1, role="stochastic_stream")}
NAMES = tuple(SPECS)


def schema(task, names):
    return SPECS


def test_numbers_are_json_numbers():
    assert P.integer(1).parse("t", "n", 200000.0) == 200000 and isinstance(P.integer(1).parse("t", "n", 3.0), int)
    assert isinstance(P.number().parse("t", "x", 2), float)
    for bad in (True, "3", None, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="kit: t n"):
            P.integer(0).parse("t", "n", bad)
    with pytest.raises(ValueError, match="whole number"):
        P.integer(0).parse("t", "n", 2.5)


def test_domains():
    with pytest.raises(ValueError, match=">= 1"):
        P.integer(1).parse("t", "n", 0)
    with pytest.raises(ValueError, match="<= 10"):
        P.integer(1, 10).parse("t", "n", 11)
    with pytest.raises(ValueError, match="> 0"):
        P.number(0, positive=True).parse("t", "x", 0)
    with pytest.raises(ValueError, match="one of"):
        P.enum("a", "b").parse("t", "m", "c")
    with pytest.raises(ValueError, match="must be a string"):
        P.enum("a").parse("t", "m", 1)
    assert P.number(0, optional=True).parse("t", "x", "") == ""
    with pytest.raises(ValueError):
        P.number(0).parse("t", "x", "")


def test_describe_lists_choices():
    d = P.enum("a", "b", role="scenario").describe()
    assert d["choices"] == ["a", "b"] and d["type"] == "string" and d["role"] == "scenario"
    assert "LABEL" not in d


def test_validate_fills_defaults_and_refuses_shape_before_schema():
    def never(task, names):
        pytest.fail("schema consulted before the shape check")
    with pytest.raises(ValueError, match=r"extra \['bogus'\], missing \['events'\]"):
        P.validate("t", {"bogus": 1}, ("events",), schema=never, label="mykit")
    with pytest.raises(ValueError, match="^mykit: expected task 't'"):
        P.validate("t", {"task": "u", "events": 1}, ("events",), schema=never, label="mykit")
    with pytest.raises(ValueError, match="string keys"):
        P.validate("t", {1: 2}, (), schema=never)
    out = P.validate("t", {"task": "t", "events": 5.0, "scale": 1, "seed": 7}, NAMES, {"mode": "fast", "knob": ""},
                     schema=schema)
    assert out == {"events": 5, "scale": 1.0, "mode": "fast", "knob": "", "seed": 7}
    assert list(out) == list(NAMES)


def test_subclass_adds_a_type_and_label():
    class Mine(P.Parameter):
        LABEL = "other"

        def parse(self, task, name, value):
            value = super().parse(task, name, value)
            if self.type == "word" and not value.isalpha():
                raise ValueError(f"{self.LABEL}: {task} {name} must be a word")
            return value
    w = Mine("word")
    assert w.parse("t", "w", "abc") == "abc"
    with pytest.raises(ValueError, match="^other: t w must be a word"):
        w.parse("t", "w", "a1")
    assert isinstance(P.integer(0, cls=Mine), Mine)
    with pytest.raises(ValueError, match="^other: t n"):
        P.integer(0, cls=Mine).parse("t", "n", -1)
