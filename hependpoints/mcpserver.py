"""A generic MCP tool server: publishes every function in the ``__all__`` of configured tool modules as an MCP tool.

The tool modules are ordinary Python packages that never import MCP: their functions' type hints, docstrings (and,
with pydantic, ``Field`` constraints) are the schema an agent sees. The list of modules comes from a
``pyproject.toml`` section (default ``[tool.mcp-server] tool_modules = ["my_tools"]``) or from the caller.

    from hependpoints import mcpserver
    mcpserver.run_server(mcpserver.configured_tool_module_names(mcpserver.pyproject_toml(__file__)),
                         name="My tools", instructions="...", transport="stdio")

The MCP SDK is an optional dependency (extra ``mcp``), imported only when a server is created; both the 1.x
``FastMCP`` and the 2.x ``MCPServer`` APIs are supported. :func:`load_site_env` reads a site file of ``NAME=value``
lines into the environment, for servers whose tools take their site settings from the environment.
"""
from __future__ import annotations

import importlib
import os
import re
import shlex
from pathlib import Path
from typing import Callable, Iterable, List, Literal, Optional, Sequence, Tuple

Transport = Literal["stdio", "streamable-http"]
SECTION = "mcp-server"


def _sdk():
    """(server class, whether host/port go to run() rather than the constructor). mcp 2.x renamed FastMCP to
    MCPServer and moved host/port from the constructor to run()."""
    try:
        from mcp.server.mcpserver import MCPServer
        return MCPServer, True
    except ImportError:
        pass
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise ImportError("the MCP SDK is not installed: pip install 'hep-endpoints[mcp]' (or 'mcp')") from exc
    return FastMCP, False


def _toml():
    try:
        import tomllib
    except ImportError:            # Python 3.10
        try:
            import tomli as tomllib
        except ImportError as exc:
            raise RuntimeError("reading pyproject.toml needs Python 3.11 (tomllib) or the tomli package") from exc
    return tomllib


def pyproject_toml(start) -> Path:
    """The first pyproject.toml in the directories above `start` (a file or directory)."""
    for directory in Path(start).resolve().parents:
        path = directory / "pyproject.toml"
        if path.exists():
            return path
    raise FileNotFoundError("no pyproject.toml above the server package")


def configured_tool_module_names(path, section: str = SECTION) -> List[str]:
    """The ``tool_modules`` list of ``[tool.<section>]`` in the pyproject.toml at `path`."""
    path = Path(path)
    config = _toml().loads(path.read_text(encoding="utf-8"))
    try:
        return list(config["tool"][section]["tool_modules"])
    except KeyError as exc:
        raise RuntimeError(f"{path} needs a [tool.{section}] section with a tool_modules list") from exc


def tool_functions(module_names: Iterable[str]) -> List[Tuple[str, Callable]]:
    """(name, function) of every exported tool of the modules, in order (each module's ``__all__``)."""
    out = []
    for module_name in module_names:
        module = importlib.import_module(module_name)
        if not hasattr(module, "__all__"):
            raise RuntimeError(f"tool module {module_name!r} must define __all__")
        out += [(name, getattr(module, name)) for name in module.__all__]
    return out


def create_server(tools: Sequence[Tuple[str, Callable]], name: str, instructions: Optional[str] = None, *,
                  host: str = "127.0.0.1", port: int = 8000):
    """An MCP server with every function of `tools` ((name, function) pairs, as from :func:`tool_functions`)
    registered as a tool under its function name."""
    cls, host_port_in_run = _sdk()
    if host_port_in_run:
        mcp = cls(name, instructions=instructions)
    else:
        mcp = cls(name, instructions=instructions, host=host, port=port)
    for _, function in tools:
        mcp.tool()(function)
    return mcp


def run_server(tools: Sequence[Tuple[str, Callable]], name: str, instructions: Optional[str] = None, *,
               transport: Transport = "stdio", host: str = "127.0.0.1", port: int = 8000) -> None:
    """Create the server and run it until the client goes away (stdio) or the process is stopped (HTTP)."""
    mcp = create_server(tools, name, instructions, host=host, port=port)
    _, host_port_in_run = _sdk()
    if host_port_in_run and transport != "stdio":
        mcp.run(transport=transport, host=host, port=port)
    else:
        mcp.run(transport=transport)


ASSIGN = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$")


def load_site_env(path, environ=os.environ, skip: Sequence[str] = ("PYTHONPATH",)) -> List[str]:
    """Set the plain ``NAME=value`` (or ``export NAME=value``) lines of a site file in ``environ``.

    Comments and blank lines are skipped; a value is read as one shell word (quotes removed) with ``$NAME`` and
    ``${NAME}`` of variables set earlier expanded, inside single quotes too (unlike a shell). Anything else
    (commands, functions) is refused: the file is configuration, not a script. Variables already set to a non-empty
    value in the environment win, so an MCP client's ``env`` block overrides the file; an empty one is replaced. Names in `skip` are ignored (PYTHONPATH is read only at interpreter start). Returns the
    names it set."""
    names = []
    for n, line in enumerate(Path(path).expanduser().read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = ASSIGN.match(line)
        if m is None:
            raise ValueError(f"{path}:{n}: not a NAME=value line")
        name, raw = m.groups()
        if name in skip:
            continue
        words = shlex.split(raw, comments=True)
        if len(words) > 1:
            raise ValueError(f"{path}:{n}: value of {name} is more than one word")
        value = words[0] if words else ""
        value = re.sub(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", lambda k: environ.get(k.group(1), ""), value)
        if not environ.get(name):
            environ[name] = value
            names.append(name)
    return names
