"""Bounded file handoff for an evaluator kit: one small text file named by a sha256-pinned FileRef, read once on the
kit host, bound to the request, written into the job and proven consumed.

A caller passes ``{"name", "kind", "uri", "sha256", "metadata"}`` with a local ``file://`` URI. ``reference`` checks
the descriptor without reading it; ``resolve`` reads the file (no symlinks, bounded size, unchanged while read),
checks its digest, runs the experiment's content validator and returns the *artifact* (the reference, the text and
what the validator found), which the kit stores with the request so a retry reuses the bound bytes even if the file
has changed or gone. ``stage_shell`` renders the job lines that write the text to ``$<out_var>/<file_name>``, check
its sha256, make it read-only and write the proof (``<proof_name>``: the artifact without its text); after the job,
``verify_result`` checks both against the bound artifact and returns a FileRef to the consumed copy, which a
downstream request can pass on. ``identity`` is the part of an artifact that names it (sha256 and metadata).

The content format is the experiment's: pass ``validate(data: bytes) -> (text, keys)``, raising ValueError for a
refused file. Every refusal is a ValueError prefixed ``<label>: ``. See docs/kit.md.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
import re
import shlex
import stat
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple
from urllib.parse import unquote, urlsplit

HEX = re.compile(r"[0-9a-f]{64}")
METADATA_KEYS = {"format", "schema_version", "renderer", "renderer_sha256"}

MESSAGES = {
    "lists": "files and inputs must be lists",
    "tasks": "files and inputs support only {tasks} {noun}",
    "one": "{task} accepts exactly one {noun} FileRef across files and inputs",
    "conflict": "{param} parameter conflicts with {noun} FileRef",
    "fields": "{noun} FileRef needs name={name}, kind={kind}, uri, sha256 and metadata",
    "sha": "{noun} sha256 must be 64 lowercase hexadecimal characters",
    "metadata": "{noun} metadata requires {format} format/renderer, schema_version={schema_version} and renderer_sha256",
    "uri": "invalid {noun} URI",
    "local": "{noun} must be a normalized local file URI readable by the kit host{refused}",
    "differs": "{noun} differs from the bound request",
    "symlink": "{noun} URI may not traverse symlinks",
    "unreadable": "cannot read {noun} on kit host: {path}",
    "bounded": "{noun} must be a bounded regular file",
    "changed": "{noun} changed while reading",
    "digest": "{noun} digest does not match FileRef",
    "artifact": "invalid bound {noun} artifact",
    "evidence": "missing or invalid consumed {noun} evidence",
    "consumed": "consumed {noun} differs from the bound artifact",
    "text": "{noun} must be nonempty {encoding} text of at most {max_bytes} bytes",
}


@dataclass(frozen=True)
class Handoff:
    """One kind of handed-off file. ``key`` names it in request records, check replies and result metadata;
    ``param``/``param_value``: with a FileRef the task's own parameter ``param`` may not be given and is admitted as
    ``param_value``; ``tasks`` (empty: any) are the tasks that accept it; ``extra`` is added to every artifact (and
    must match on a bound one); ``refused_roots`` are top-level directories a URI may not point into."""
    format: str
    label: str = "kit"
    noun: str = "file"
    name: str = "file"
    kind: str = "file"
    key: str = "file"
    param: str = ""
    param_value: Any = ""
    schema_version: int = 1
    renderer: Optional[str] = None            # default: the format
    max_bytes: int = 256 * 1024
    encoding: str = "ascii"
    validate: Optional[Callable[[bytes], Tuple[str, list]]] = None
    tasks: Sequence[str] = ()
    out_var: str = "HEPEP_OUT"
    path_var: str = "HEPEP_HANDOFF"
    file_name: str = "handoff.txt"
    proof_name: str = "handoff-artifact.json"
    refused_roots: Sequence[str] = ()
    refused_label: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)
    messages: Mapping[str, str] = field(default_factory=dict)

    def _error(self, what, **kw):
        template = {**MESSAGES, **self.messages}[what]
        refused = f", not on {self.refused_label}" if self.refused_label else ""
        fields = dict(noun=self.noun, name=self.name, kind=self.kind, param=self.param, format=self.format,
                      schema_version=self.schema_version, encoding=self.encoding, max_bytes=self.max_bytes,
                      refused=refused, tasks=" / ".join(self.tasks))
        return ValueError(f"{self.label}: " + template.format(**{**fields, **kw}))

    # -- descriptor -------------------------------------------------------------------------------------------------
    def reference(self, files, inputs, params) -> Optional[dict]:
        """The one FileRef of a request (files + inputs), checked without reading it; None when there is none."""
        if not isinstance(files, list) or not isinstance(inputs, list):
            raise self._error("lists")
        refs = files + inputs
        if not refs:
            return None
        if self.tasks and params.get("task") not in self.tasks:
            raise self._error("tasks")
        if len(refs) != 1:
            raise self._error("one", task=params.get("task") or "this task")
        if self.param and self.param in params:
            raise self._error("conflict")
        return self._checked(refs[0])

    def _checked(self, ref):
        required = {"name", "kind", "uri", "sha256", "metadata"}
        if not isinstance(ref, dict) or set(ref) != required or ref.get("kind") != self.kind or ref.get("name") != self.name:
            raise self._error("fields")
        if not isinstance(ref["sha256"], str) or not HEX.fullmatch(ref["sha256"]):
            raise self._error("sha")
        meta = ref["metadata"]
        renderer = self.renderer or self.format
        if (not isinstance(meta, dict) or set(meta) != METADATA_KEYS
                or meta.get("format") != self.format or meta.get("renderer") != renderer
                or type(meta.get("schema_version")) is not int or meta["schema_version"] != self.schema_version
                or not isinstance(meta.get("renderer_sha256"), str) or not HEX.fullmatch(meta["renderer_sha256"])):
            raise self._error("metadata")
        self.local_path(ref["uri"])
        return {**ref, "metadata": dict(meta)}

    def _refused(self, path):
        parts = path.split("/", 2)
        return len(parts) == 3 and parts[0] == "" and parts[1] in self.refused_roots

    def local_path(self, uri) -> Path:
        """The kit-host path of a normalized ``file://`` URI (no host, query, fragment, ``..`` or refused root)."""
        if not isinstance(uri, str) or any(ord(c) < 32 or ord(c) == 127 for c in uri):
            raise self._error("uri")
        try:
            parts = urlsplit(uri)
        except ValueError as exc:
            raise self._error("uri") from exc
        path = unquote(parts.path, errors="strict")
        if (parts.scheme != "file" or parts.netloc not in ("", "localhost") or parts.query or parts.fragment
                or not path.startswith("/") or path.startswith("//") or os.path.normpath(path) != path
                or any(ord(c) < 32 or ord(c) == 127 for c in path) or self._refused(path)):
            raise self._error("local")
        return Path(path)

    @staticmethod
    def identity(artifact) -> Optional[dict]:
        if artifact is None:
            return None
        ref = artifact.get("reference", artifact)
        return {"sha256": ref["sha256"], "metadata": dict(ref["metadata"])}

    # -- content ----------------------------------------------------------------------------------------------------
    def validate_text(self, data: bytes):
        """(text, keys): the experiment's validator, or nonempty bounded text in the handoff's encoding."""
        if self.validate is not None:
            return self.validate(data)
        if not isinstance(data, bytes) or not data or len(data) > self.max_bytes:
            raise self._error("text")
        try:
            text = data.decode(self.encoding)
        except UnicodeDecodeError as exc:
            raise self._error("text") from exc
        return text, []

    def resolve(self, ref, saved=None) -> Optional[dict]:
        """The artifact of a checked reference: the saved one of a bound request (same identity, revalidated), or
        the file read now."""
        if ref is None:
            if saved is not None:
                raise self._error("differs")
            return None
        if saved is not None:
            if self.identity(ref) != self.identity(saved):
                raise self._error("differs")
            self.validate_artifact(saved)
            return saved
        path = self.local_path(ref["uri"])
        for parent in (*reversed(path.parents), path):
            try:
                if stat.S_ISLNK(parent.lstat().st_mode):
                    raise self._error("symlink")
            except OSError as exc:
                raise self._error("unreadable", path=path) from exc
        flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(path, flags)
            with os.fdopen(fd, "rb") as stream:
                before = os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode) or before.st_size > self.max_bytes:
                    raise self._error("bounded")
                data = stream.read(self.max_bytes + 1)
                after = os.fstat(stream.fileno())
                fields = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                if fields(before) != fields(after):
                    raise self._error("changed")
        except OSError as exc:
            raise self._error("unreadable", path=path) from exc
        if hashlib.sha256(data).hexdigest() != ref["sha256"]:
            raise self._error("digest")
        text, keys = self.validate_text(data)
        return {"reference": ref, "text": text, "size": len(data), "parameter_keys": keys, **self.extra}

    def validate_artifact(self, artifact):
        ref = self._checked(artifact["reference"])
        text, keys = self.validate_text(artifact["text"].encode(self.encoding))
        if (len(text.encode(self.encoding)) != artifact["size"] or keys != artifact["parameter_keys"]
                or hashlib.sha256(text.encode(self.encoding)).hexdigest() != ref["sha256"]
                or any(artifact[k] != v for k, v in self.extra.items())):
            raise self._error("artifact")

    # -- job side ---------------------------------------------------------------------------------------------------
    def proof(self, artifact) -> dict:
        return {k: v for k, v in artifact.items() if k != "text"}

    def stage_shell(self, artifact) -> str:
        """Job lines writing the bound text to $<path_var> (= $<out_var>/<file_name>, read-only, digest checked) and
        the proof beside it; the output directory is canonicalized first (it may be reached through a symlink)."""
        self.validate_artifact(artifact)
        out, var = self.out_var, self.path_var
        return (f"{out}=$(readlink -f \"${out}\") || exit 3\n"
                + f"{var}=\"${out}/{self.file_name}\"\n"
                + f"printf '%s' {shlex.quote(artifact['text'])} > \"${var}\" || exit 3\n"
                + f"printf '%s  %s\\n' {shlex.quote(artifact['reference']['sha256'])} \"${var}\" | sha256sum -c - >/dev/null || exit 3\n"
                + f"chmod 400 \"${var}\" || exit 3\n"
                + f"printf '%s\\n' {shlex.quote(json.dumps(self.proof(artifact), sort_keys=True))} > \"${out}/{self.proof_name}\" || exit 3\n")

    def verify_result(self, out, artifact) -> dict:
        """A FileRef to the consumed copy in the fetched output directory `out`, after checking it and the proof."""
        self.validate_artifact(artifact)
        try:
            data = (Path(out) / self.file_name).read_bytes()
            proof = json.loads((Path(out) / self.proof_name).read_text())
        except (OSError, ValueError) as exc:
            raise self._error("evidence") from exc
        if data != artifact["text"].encode(self.encoding) or proof != self.proof(artifact):
            raise self._error("consumed")
        return {**artifact["reference"], "uri": (Path(out) / self.file_name).resolve().as_uri()}

    def contract(self) -> Dict[str, Any]:
        """What a kit's describe() publishes about this handoff."""
        return {"format": self.format, "schema_version": self.schema_version, "max_bytes": self.max_bytes,
                "name": self.name, "kind": self.kind}
