"""The generic MCP tool server: tool modules from pyproject.toml, tool registration (against a stand-in SDK for both
the 1.x and 2.x APIs), and site files."""
import sys
import textwrap

import pytest

from hependpoints import mcpserver as S


@pytest.fixture
def tool_pkg(tmp_path, monkeypatch):
    pkg = tmp_path / "proj" / "my_tools"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(textwrap.dedent('''
        def alpha(x: int) -> int:
            """Double x."""
            return 2 * x

        def beta() -> str:
            return "b"

        def hidden():
            pass

        __all__ = ["alpha", "beta"]
        '''))
    (tmp_path / "proj" / "no_all.py").write_text("def f():\n    pass\n")
    (tmp_path / "proj" / "pyproject.toml").write_text('[tool.mcp-server]\ntool_modules = ["my_tools"]\n'
                                                     '[tool.other]\nx = 1\n')
    monkeypatch.syspath_prepend(str(tmp_path / "proj"))
    yield tmp_path / "proj"
    for m in ("my_tools", "no_all"):
        sys.modules.pop(m, None)


def test_tool_modules_from_pyproject(tool_pkg):
    pytest.importorskip("tomllib" if sys.version_info >= (3, 11) else "tomli")
    path = S.pyproject_toml(tool_pkg / "my_tools" / "__init__.py")
    assert path == tool_pkg / "pyproject.toml"
    assert S.configured_tool_module_names(path) == ["my_tools"]
    with pytest.raises(RuntimeError, match=r"\[tool.other\] section with a tool_modules list"):
        S.configured_tool_module_names(path, section="other")


def test_tool_functions(tool_pkg):
    tools = S.tool_functions(["my_tools"])
    assert [n for n, _ in tools] == ["alpha", "beta"] and tools[0][1](3) == 6
    with pytest.raises(RuntimeError, match="must define __all__"):
        S.tool_functions(["no_all"])


class FakeSDK:
    instances = []

    def __init__(self, name, instructions=None, **kw):
        self.name, self.instructions, self.kw, self.tools, self.runs = name, instructions, kw, [], []
        FakeSDK.instances.append(self)

    def tool(self):
        def register(f):
            self.tools.append(f.__name__)
            return f
        return register

    def run(self, **kw):
        self.runs.append(kw)


@pytest.mark.parametrize("v2", [True, False])
def test_create_and_run_server(tool_pkg, monkeypatch, v2):
    monkeypatch.setattr(S, "_sdk", lambda: (FakeSDK, v2))
    tools = S.tool_functions(["my_tools"])
    mcp = S.create_server(tools, "My tools", "use alpha", host="0.0.0.0", port=9000)
    assert mcp.tools == ["alpha", "beta"] and mcp.name == "My tools" and mcp.instructions == "use alpha"
    assert mcp.kw == ({} if v2 else {"host": "0.0.0.0", "port": 9000})
    S.run_server(tools, "My tools", transport="streamable-http", host="h", port=1)
    assert FakeSDK.instances[-1].runs == [{"transport": "streamable-http", "host": "h", "port": 1} if v2 else
                                          {"transport": "streamable-http"}]
    S.run_server(tools, "My tools")
    assert FakeSDK.instances[-1].runs == [{"transport": "stdio"}]


def test_sdk_missing_is_a_clear_error(monkeypatch):
    for m in ("mcp", "mcp.server", "mcp.server.mcpserver", "mcp.server.fastmcp"):
        monkeypatch.setitem(sys.modules, m, None)
    with pytest.raises(ImportError, match=r"hep-endpoints\[mcp\]"):
        S._sdk()


def test_load_site_env(tmp_path):
    f = tmp_path / "site.env"
    f.write_text("# comment\n\nexport A=/x/y\nB=\"$A/z\"\nC='q'  # trailing\nPYTHONPATH=/ignored\nD=${A}1\n")
    env = {"C": "kept"}
    assert S.load_site_env(f, env) == ["A", "B", "D"]
    assert env == {"A": "/x/y", "B": "/x/y/z", "C": "kept", "D": "/x/y1"}
    env = {}
    assert S.load_site_env(f, env, skip=()) == ["A", "B", "C", "PYTHONPATH", "D"]


@pytest.mark.parametrize("line", ["source other.sh", "A=$(id)x y", "A=one two"])
def test_load_site_env_refuses_scripts(tmp_path, line):
    f = tmp_path / "site.env"
    f.write_text(line + "\n")
    with pytest.raises(ValueError):
        S.load_site_env(f, {})
