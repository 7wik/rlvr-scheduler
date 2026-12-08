"""EditCodec: one generic parser for "VERB field field ... / END" answers, driven by a task schema.

The schema (tasks/<task>.yaml) names the verb and the fields. This file handles what every task shares:
splitting lines, the END marker, type checks for `id` and `time` fields, duplicates, error codes and
rendering. Everything that depends on the task (prompt, ids, grid, shift range, apply, diff) is asked
of the task's adapter, so a new task adds a yaml and an adapter, and this parser stays as it is.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from rlvr_scheduler.codecs.intraday import IntradayAdapter
from rlvr_scheduler.interfaces import Codec, Edit, Edits, Instance, ParseError, Question

ADAPTERS = {"intraday": IntradayAdapter}
FIELD_TYPES = {"id", "time"}          # Phase 1 only; `int` and `enum` arrive with SET in Phase 2
TIME_RE = re.compile(r"([0-9]{2}):([0-9]{2})")   # exactly two ASCII digits each


class _Reject(Exception):
    """Internal signal: this line is bad. Turned into a ParseError, never escapes decode."""

    def __init__(self, code: str, message: str):
        self.code, self.message = code, message


def load_schema(task: str) -> dict[str, Any]:
    """Read tasks/<task>.yaml (next to this file) and check it only uses field types we support."""
    with open(Path(__file__).parent / "tasks" / f"{task}.yaml") as f:
        schema = yaml.safe_load(f)
    for field in schema["fields"]:
        if field["type"] not in FIELD_TYPES:
            raise ValueError(f"{task}.yaml: field type {field['type']!r} is not supported yet")
    return schema


class EditCodec(Codec):
    """The Codec contract for any task described by an edit schema plus an adapter."""

    def __init__(self, task: str = "intraday"):
        self.schema = load_schema(task)
        self.verb: str = self.schema["verb"]
        self.fields: list[dict[str, Any]] = self.schema["fields"]
        self.adapter = ADAPTERS[task]()

    # ---------------------------------------------------------------- the contract
    def encode(self, question: Question) -> str:
        """The prompt text (built by the adapter). Raises ValueError if the instance breaks a task assumption."""
        self.adapter.check(question)
        return self.adapter.encode(question)

    def decode(self, text: str, question: Question) -> Edits | ParseError:
        """Parse the answer into Edits, or return the FIRST error found. Never raises on bad text:
        a bad answer is a ParseError. It raises ValueError only for a bad INSTANCE (task assumption
        broken), which is a data problem, not the model's fault. Lines keep their order; only render sorts."""
        self.adapter.check(question)
        known = self.adapter.all_ids(question)
        allowed = {f["name"]: self.adapter.list_ids(question, f["from"])
                   for f in self.fields if f["type"] == "id"}
        items: list[Edit] = []
        seen: set[tuple] = set()
        # split("\n") (not splitlines) so line numbers match what an editor shows.
        for number, raw in enumerate(text.split("\n"), start=1):
            line = raw.strip()
            if not line:
                continue
            if line == "END":
                return Edits(tuple(items))   # anything after END is ignored (owner decision 1)
            try:
                edit = self._parse_line(line, question, known, allowed)
                key = tuple(edit.values[f["name"]] for f in self.fields if f["type"] == "id")
                if key in seen:
                    raise _Reject("duplicate", f"{' '.join(key)} is edited twice")
            except _Reject as r:
                return ParseError(r.code, number, r.message)
            seen.add(key)
            items.append(edit)
        return ParseError("missing_end", None, "no END line")

    def apply(self, edits: Edits, question: Question) -> Instance:
        """A new Instance with the edits applied (the adapter never mutates the question)."""
        return self.adapter.apply(edits, question)

    def render(self, edits: Edits) -> str:
        """Edit lines sorted by their field values in schema order, then END."""
        names = [f["name"] for f in self.fields]
        ordered = sorted(edits.items, key=lambda e: tuple(e.values[n] for n in names))
        lines = [" ".join([e.verb] + [self._format(f, e.values[f["name"]]) for f in self.fields])
                 for e in ordered]
        return "\n".join(lines + ["END"])

    def diff(self, question: Question, revised: Instance) -> Edits:
        """A solver's revised Instance as Edits (raises ValueError if edits can't express it)."""
        return self.adapter.diff(question, revised)

    # ---------------------------------------------------------------- line parsing
    def _parse_line(self, line: str, q: Question, known: set[str],
                    allowed: dict[str, set[str]]) -> Edit:
        """One non-blank line -> Edit. Checks run in a fixed order (token count, verb, then each field
        in schema order, then range) so a line with several problems always gets the same code."""
        tokens = line.split()
        if len(tokens) != 1 + len(self.fields):
            raise _Reject("bad_line", f"expected {1 + len(self.fields)} tokens, got {len(tokens)}")
        if tokens[0] != self.verb:
            raise _Reject("unknown_verb", f"{tokens[0]!r} is not {self.verb}")
        values: dict[str, Any] = {}
        for field, token in zip(self.fields, tokens[1:]):
            if field["type"] == "id":
                values[field["name"]] = self._check_id(token, known, allowed[field["name"]])
            else:
                values[field["name"]] = self._check_time(token, q, field["grid"])
        if not self.adapter.in_range(q, values):
            raise _Reject("out_of_range", "before the reoptimization time or outside the shift")
        return Edit(self.verb, values)

    def _check_id(self, token: str, known: set[str], allowed: set[str]) -> str:
        """The id must exist (unknown_id) and be one the line may name (not_movable)."""
        if token not in known:
            raise _Reject("unknown_id", f"no such id {token!r}")
        if token not in allowed:
            raise _Reject("not_movable", f"{token} may not be moved")
        return token

    def _check_time(self, token: str, q: Question, grid: str) -> datetime:
        """The time must be HH:MM (00-23, 00-59) and sit on the task's grid."""
        m = TIME_RE.fullmatch(token)
        if not m or int(m[1]) > 23 or int(m[2]) > 59:
            raise _Reject("bad_line", f"{token!r} is not a HH:MM time")
        t = self.adapter.to_time(q, int(m[1]), int(m[2]))
        if not self.adapter.on_grid(q, t, grid):
            raise _Reject("off_grid", f"{token} is not on the grid")
        return t

    def _format(self, field: dict[str, Any], value: Any) -> str:
        """A typed value back to its text form (the inverse of the checks above)."""
        return value.strftime("%H:%M") if field["type"] == "time" else str(value)
