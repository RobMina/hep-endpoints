"""A sized GPU-request gate for agent tools: GPU work starts only with explicit approval and under a site cap.

A tool that would submit GPU jobs first sizes the request (:func:`request_size`: jobs, GPUs per job, GPU-hours at the
wall-time limits, and the expected GPU-hours where the caller has measured rates), then asks :meth:`GpuGate.check`:

* the cap is a site setting, never a tool argument: the most GPU-hours (at the wall limits) one call may request,
  read from ``$HEPEP_GPU_HOURS_CAP`` (or the caller's own variable name, ``cap_var``); unset or 0 turns GPU jobs off;
* a request over the cap is an ``error`` naming the cap;
* a request within the cap without the approval flag (``allow_gpu`` by default) is ``needs_approval``: the agent
  shows the size to the user and repeats the call with the flag only after the user approved it;
* a dry run (size and check only) passes without the flag.

The reply carries the request size (``metadata.gpu_request``) and the cap (``metadata.gpu_hours_cap``), so the user
sees what they approve. :class:`Refusal` is a plain record; a tool server converts it to its own reply type.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

CAP_VAR = "HEPEP_GPU_HOURS_CAP"
BASIS = ("requested = jobs x GPUs x wall limit (the cap is checked against this); expected = the measured rates of "
         "the docs, queue not included")
UNMEASURED = "; not measured for this task"


def request_size(jobs: List[Any], gpus: int, minutes: int, expected: Iterable[Optional[Tuple[float, float]]],
                 gpu_type: str = "gpu", basis: str = BASIS, unmeasured: str = UNMEASURED) -> Dict[str, Any]:
    """The size of a GPU request: ``len(jobs)`` jobs of ``gpus`` GPUs of ``gpu_type`` with a wall limit of
    ``minutes``; ``expected`` holds per job the (low, high) expected wall minutes, or None where not measured.
    GPU-hours requested = jobs x GPUs x wall limit (what the cap is checked against); expected GPU-hours are given
    only when every job has a measured range (high ends capped at the wall limit)."""
    exp = list(expected)
    known = all(e is not None for e in exp)
    return {
        "jobs": len(jobs), "gpus_per_job": gpus, "gpu_type": gpu_type, "wall_limit_minutes_per_job": minutes,
        "gpu_hours_requested": round(len(jobs) * gpus * minutes / 60, 2),
        "gpu_hours_expected": ([round(sum(e[0] for e in exp) * gpus / 60, 2),
                                round(sum(min(e[1], minutes) for e in exp) * gpus / 60, 2)] if known else None),
        "expected_minutes_per_job": exp if known else None,
        "basis": basis + ("" if known else unmeasured),
    }


def describe(size: Dict[str, Any]) -> str:
    """One line: '<jobs> GPU job(s) of <gpus> <type>, <h> GPU-h at the wall limits[, <lo>-<hi> GPU-h expected]'."""
    text = (f"{size['jobs']} GPU job(s) of {size['gpus_per_job']} {size['gpu_type']}, "
            f"{size['gpu_hours_requested']} GPU-h at the wall limits")
    if size["gpu_hours_expected"]:
        lo, hi = size["gpu_hours_expected"]
        text += f", {lo}-{hi} GPU-h expected"
    return text


@dataclass
class Refusal:
    """Why a GPU request does not go ahead: status ``error`` or ``needs_approval``, a message, and metadata
    (``gpu_request``: the size, ``gpu_hours_cap``: the cap)."""
    status: str
    message: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class GpuGate:
    """The gate of one tool server. ``cap_var``: the variable holding the cap (default $HEPEP_GPU_HOURS_CAP);
    ``approve_flag``: the tool argument named in the needs_approval message."""

    def __init__(self, cap_var: str = CAP_VAR, approve_flag: str = "allow_gpu", environ=None):
        self.cap_var, self.approve_flag = cap_var, approve_flag
        self.environ = os.environ if environ is None else environ

    def cap(self) -> float:
        """The most GPU-hours (at the jobs' wall-time limits) one call may request; 0 (GPU jobs off) when unset, empty
        or not positive. ValueError when the setting is not a number."""
        raw = self.environ.get(self.cap_var, "0") or "0"
        try:
            cap = float(raw)
        except ValueError:
            raise ValueError(f"{self.cap_var}={raw!r} is not a number") from None
        return cap if cap > 0 else 0.0

    def check(self, size: Dict[str, Any], allow: bool, dry_run: bool = False) -> Optional[Refusal]:
        """None when the request may go ahead; otherwise the refusal (with the request size)."""
        cap = self.cap()
        meta = {"gpu_request": size, "gpu_hours_cap": cap}
        want = size["gpu_hours_requested"]
        text = describe(size)
        if cap == 0:
            return Refusal("error", f"GPU jobs are off on this server ({self.cap_var} unset or 0). Request: {text}.",
                           meta)
        if want > cap:
            return Refusal("error", f"request exceeds the configured cap of {cap} GPU-h ({self.cap_var}): {text}.",
                           meta)
        if not allow and not dry_run:
            return Refusal("needs_approval",
                           f"not submitted: {text}. Get the user's approval for this request, then call again with "
                           f"{self.approve_flag}=true.", meta)
        return None
