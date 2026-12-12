"""Bounded sha-pinned file handoff (hependpoints.handoff) with temporary files and a local bash."""
import hashlib
import subprocess

import pytest

from hependpoints.handoff import Handoff

META = {"format": "cardtext", "schema_version": 1, "renderer": "cardtext", "renderer_sha256": "a" * 64}


def keys_of(data):
    text = data.decode("ascii")
    keys = sorted(line.split("=")[0].strip() for line in text.splitlines() if "=" in line)
    if not keys:
        raise ValueError("t: no settings")
    return text, keys


H = Handoff(format="cardtext", label="t", noun="card", name="card", kind="card", key="card", param="card",
            param_value="default", validate=keys_of, tasks=("scan",), out_var="T_OUT", path_var="T_CARD",
            file_name="card.txt", proof_name="card-proof.json", refused_roots=("tape",), refused_label="tape",
            extra={"note": "render-only"})


def ref(path, text="a = 1\nb = 2\n"):
    path.write_text(text)
    return {"name": "card", "kind": "card", "uri": path.resolve().as_uri(),
            "sha256": hashlib.sha256(text.encode()).hexdigest(), "metadata": dict(META)}


def test_reference_checks_descriptor_only(tmp_path):
    r = ref(tmp_path / "c.txt")
    assert H.reference([r], [], {"task": "scan"}) == r
    assert H.reference([], [], {"task": "other"}) is None
    with pytest.raises(ValueError, match="^t: files and inputs support only scan card"):
        H.reference([r], [], {"task": "other"})
    with pytest.raises(ValueError, match="exactly one"):
        H.reference([r], [r], {"task": "scan"})
    with pytest.raises(ValueError, match="card parameter conflicts"):
        H.reference([r], [], {"task": "scan", "card": "x"})
    with pytest.raises(ValueError, match="name=card, kind=card"):
        H.reference([{**r, "kind": "other"}], [], {"task": "scan"})
    with pytest.raises(ValueError, match="sha256"):
        H.reference([{**r, "sha256": "A" * 64}], [], {"task": "scan"})
    with pytest.raises(ValueError, match="cardtext format/renderer, schema_version=1"):
        H.reference([{**r, "metadata": {**META, "schema_version": True}}], [], {"task": "scan"})
    for uri in ("http://x/c.txt", "file://host/c.txt", "file:///a/../c.txt", "file:///tape/c.txt", "file:///c?x"):
        with pytest.raises(ValueError, match="normalized local file URI readable by the kit host, not on tape"):
            H.reference([{**r, "uri": uri}], [], {"task": "scan"})
    with pytest.raises(ValueError, match="must be lists"):
        H.reference(None, [], {"task": "scan"})
    any_task = Handoff(format="cardtext", label="t", noun="card", name="card", kind="card")
    with pytest.raises(ValueError, match="^t: this task accepts exactly one card FileRef"):
        any_task.reference([r], [r], {})                                # no task given: a refusal, not KeyError


def test_resolve_binds_bytes_and_survives_removal(tmp_path):
    r = ref(tmp_path / "c.txt")
    artifact = H.resolve(r)
    assert artifact == {"reference": r, "text": "a = 1\nb = 2\n", "size": 12, "parameter_keys": ["a", "b"],
                        "note": "render-only"}
    (tmp_path / "c.txt").unlink()
    assert H.resolve(r, saved=artifact) is artifact
    assert H.identity(artifact) == {"sha256": r["sha256"], "metadata": META}
    with pytest.raises(ValueError, match="differs from the bound request"):
        H.resolve(None, saved=artifact)
    with pytest.raises(ValueError, match="invalid bound card artifact"):
        H.resolve(r, saved={**artifact, "note": "changed"})


def test_resolve_refusals(tmp_path):
    r = ref(tmp_path / "c.txt")
    (tmp_path / "c.txt").write_text("a = 3\n")
    with pytest.raises(ValueError, match="digest does not match"):
        H.resolve(r)
    (tmp_path / "real").mkdir()
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "real", target_is_directory=True)
    r2 = ref(tmp_path / "real" / "c.txt")
    with pytest.raises(ValueError, match="symlinks"):
        H.resolve({**r2, "uri": (link / "c.txt").absolute().as_uri()})
    big = ref(tmp_path / "big.txt", "a = 1\n" * 50000)
    with pytest.raises(ValueError, match="bounded regular file"):
        H.resolve(big)
    with pytest.raises(ValueError, match="cannot read card"):
        H.resolve({**r, "uri": (tmp_path / "gone.txt").resolve().as_uri()})
    empty = ref(tmp_path / "e.txt", "no settings\n")
    with pytest.raises(ValueError, match="no settings"):
        H.resolve(empty)


def test_staged_job_writes_checks_and_proves(tmp_path):
    artifact = H.resolve(ref(tmp_path / "c.txt", "a = 1\nb = 'it''s'\n"))
    out = tmp_path / "physical"
    out.mkdir()
    alias = tmp_path / "out"
    alias.symlink_to(out, target_is_directory=True)
    body = f"T_OUT={alias}\n" + H.stage_shell(artifact) + 'printf "%s" "$T_CARD"'
    result = subprocess.run(["bash", "-c", body], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout == str(out.resolve() / "card.txt")
    consumed = H.verify_result(out, artifact)
    assert consumed["uri"] == (out / "card.txt").resolve().as_uri() and consumed["sha256"] == artifact["reference"]["sha256"]
    (out / "card.txt").chmod(0o600)
    (out / "card.txt").write_text("a = 2\n")
    with pytest.raises(ValueError, match="consumed card differs"):
        H.verify_result(out, artifact)
    (out / "card-proof.json").unlink()
    with pytest.raises(ValueError, match="missing or invalid consumed card evidence"):
        H.verify_result(out, artifact)


def test_default_validator_and_messages(tmp_path):
    plain = Handoff(format="raw")
    text = "hello\n"
    (tmp_path / "f").write_text(text)
    r = {"name": "file", "kind": "file", "uri": (tmp_path / "f").resolve().as_uri(),
         "sha256": hashlib.sha256(text.encode()).hexdigest(),
         "metadata": {"format": "raw", "schema_version": 1, "renderer": "raw", "renderer_sha256": "b" * 64}}
    assert plain.reference([], [r], {"task": "anything"}) == r
    assert plain.resolve(r)["parameter_keys"] == []
    assert plain.contract()["format"] == "raw"
    custom = Handoff(format="raw", messages={"uri": "bad address for {noun}"})
    with pytest.raises(ValueError, match="^kit: bad address for file$"):
        custom.local_path(3)
