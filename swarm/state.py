"""Typed swarm state: the schema every handoff is validated against.

Stdlib only. Pydantic is NOT installed on the Spark (checked 2026-11-20),
so validation is explicit: frozen dataclasses for shape, ``validate_state``
for runtime type checks and stage gates. There is one rule that makes the
whole library work: **the supervisor validates the state after every agent
returns, before anything else sees it**. A bad handoff never propagates.

Contract for agents (see :mod:`swarm.agents`):

- An agent fills in *its own* fields and returns the state. It must not
  change ``stage``, ``verdict`` or ``outcome`` - the supervisor owns all
  stage transitions and the final verdict.
- Agents must not mutate the state they receive (it is frozen); they
  return a new state via :func:`evolve`, which validates before returning.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

from .errors import StateValidationError


class Role(str, Enum):
    """Agent roles. Mirrors the real Spark team in ``team/roles/*.md``.

    - RESEARCHER: survey the problem first (team model: qwen3.8).
    - CODER: write the code / diff (team model: qwen3-coder:30b).
    - REVIEWER: read-only review of the diff, never its own code
      (team model: muse-glimmer, fallback qwen3.6).
    - QA: run tests / builds, deliver a pass/fail verdict
      (team model: qwen3.8 + deterministic test runner).
    - DESIGNER: UI/UX review against the Material 3 design law.
    - SUPERVISOR: not an agent role - the orchestrator (this library).
    """

    RESEARCHER = "researcher"
    CODER = "coder"
    REVIEWER = "reviewer"
    QA = "qa"
    DESIGNER = "designer"
    SUPERVISOR = "supervisor"


#: The model each role uses on the real Spark team (team/roles/*.md,
#: team/team-workflow.md). Informational only - the library never calls a
#: model; see :mod:`swarm.ollama` for the optional local-model adapter.
ROLE_MODELS = {
    Role.RESEARCHER: "qwen3.8 via Ollama",
    Role.CODER: "qwen3-coder:30b via Ollama",
    Role.REVIEWER: "muse-glimmer via Ollama (fallback qwen3.6)",
    Role.QA: "qwen3.8 via Ollama + deterministic test runner",
    Role.DESIGNER: "Material 3 guidance (no model; screenshot review)",
}


class Stage(str, Enum):
    """Where a run is in the topology."""

    RESEARCH = "research"
    CODE = "code"
    REVIEW = "review"
    QA = "qa"
    DESIGN = "design"
    DONE = "done"
    ESCALATED = "escalated"


class Verdict(str, Enum):
    """A single review vote, or the run's final verdict."""

    APPROVE = "approve"
    REQUEST_CHANGES = "request_changes"
    ESCALATE = "escalate"


class Outcome(str, Enum):
    """The run's final outcome (set by the supervisor only)."""

    APPROVED = "approved"
    ESCALATED = "escalated"


@dataclass(frozen=True)
class Vote:
    """One reviewer's recorded vote.

    ``verdict`` is APPROVE or REQUEST_CHANGES only - ESCALATE is a
    supervisor outcome, never a reviewer vote. ``round`` is the correction
    round the vote belongs to (1 = first review); votes from earlier
    rounds stay on the state for the audit trail, and tallying filters
    by round.
    """

    voter: str
    verdict: Verdict
    reason: str
    round: int = 1


@dataclass(frozen=True)
class Handoff:
    """One validated handoff between two roles, for the audit trail."""

    from_role: Role
    to_role: Role
    stage: Stage
    seq: int


@dataclass(frozen=True)
class SwarmState:
    """The typed state passed between agents.

    Every field is declared with a type and validated by
    :func:`validate_state` on every handoff. Fields an agent does not
    own stay as they are; the supervisor fills ``stage`` / ``verdict`` /
    ``outcome`` / ``handoffs``.
    """

    task_id: str
    task: str
    stage: Stage = Stage.RESEARCH
    research_notes: list[str] = field(default_factory=list)
    design_notes: list[str] = field(default_factory=list)
    code: str | None = None
    review_votes: list[Vote] = field(default_factory=list)
    verdict: Verdict | None = None
    correction_round: int = 0
    attempts: dict[str, int] = field(default_factory=dict)
    handoffs: list[Handoff] = field(default_factory=list)
    qa_notes: list[str] = field(default_factory=list)
    qa_passed: bool | None = None
    errors: list[str] = field(default_factory=list)
    outcome: Outcome | None = None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _fail(where: str, msg: str) -> None:
    raise StateValidationError(f"{where}: {msg}")


def _is_int(value: Any) -> bool:
    # bool is a subclass of int - True/1 must not pass as an int field.
    return isinstance(value, int) and not isinstance(value, bool)


def _check_str(value: Any, where: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        _fail(where, f"field '{field_name}' must be a non-empty string")


def _check_str_list(value: Any, where: str, field_name: str) -> None:
    if not isinstance(value, list):
        _fail(where, f"field '{field_name}' must be a list of strings")
    for i, item in enumerate(value):
        if not isinstance(item, str):
            _fail(where, f"field '{field_name}[{i}]' must be a string")


def validate_state(state: Any, *, where: str = "state") -> SwarmState:
    """Validate a state against the schema. Returns the state unchanged.

    Checks, in order: it is a :class:`SwarmState`; every field has the
    declared type; then the stage gates - the invariants that make a
    handoff meaningful:

    - REVIEW / QA: research happened (``research_notes`` non-empty)
      and code exists.
    - DONE: verdict is APPROVE and outcome is APPROVED.
    - ESCALATED: outcome is ESCALATED and at least one error is recorded
      (an escalation is never silent).
    - QA notes present implies ``qa_passed`` was decided (not None).
    """
    if not isinstance(state, SwarmState):
        _fail(where, f"expected SwarmState, got {type(state).__name__}")
    _check_str(state.task_id, where, "task_id")
    _check_str(state.task, where, "task")
    if not isinstance(state.stage, Stage):
        _fail(where, f"field 'stage' must be a Stage, got {state.stage!r}")
    _check_str_list(state.research_notes, where, "research_notes")
    _check_str_list(state.design_notes, where, "design_notes")
    if state.code is not None and (not isinstance(state.code, str)
                                   or not state.code.strip()):
        _fail(where, "field 'code' must be None or a non-empty string")
    if not isinstance(state.review_votes, list):
        _fail(where, "field 'review_votes' must be a list of Vote")
    for i, vote in enumerate(state.review_votes):
        vwhere = f"{where}.review_votes[{i}]"
        if not isinstance(vote, Vote):
            _fail(vwhere, f"expected Vote, got {type(vote).__name__}")
        _check_str(vote.voter, vwhere, "voter")
        if vote.verdict not in (Verdict.APPROVE, Verdict.REQUEST_CHANGES):
            _fail(vwhere, "vote verdict must be approve or request_changes "
                          "(escalate is a supervisor outcome, not a vote)")
        if not isinstance(vote.reason, str):
            _fail(vwhere, "field 'reason' must be a string")
        if not _is_int(vote.round) or vote.round < 1:
            _fail(vwhere, "field 'round' must be an int >= 1")
    if state.verdict is not None and not isinstance(state.verdict, Verdict):
        _fail(where, f"field 'verdict' must be a Verdict, got {state.verdict!r}")
    if not _is_int(state.correction_round) or state.correction_round < 0:
        _fail(where, "field 'correction_round' must be an int >= 0")
    if not isinstance(state.attempts, dict):
        _fail(where, "field 'attempts' must be a dict of role -> int")
    for role, count in state.attempts.items():
        if not isinstance(role, str):
            _fail(where, "field 'attempts' keys must be role-name strings")
        if not _is_int(count) or count < 0:
            _fail(where, f"field 'attempts[{role!r}]' must be an int >= 0")
    if not isinstance(state.handoffs, list):
        _fail(where, "field 'handoffs' must be a list of Handoff")
    for i, handoff in enumerate(state.handoffs):
        hwhere = f"{where}.handoffs[{i}]"
        if not isinstance(handoff, Handoff):
            _fail(hwhere, f"expected Handoff, got {type(handoff).__name__}")
        if not isinstance(handoff.from_role, Role):
            _fail(hwhere, "field 'from_role' must be a Role")
        if not isinstance(handoff.to_role, Role):
            _fail(hwhere, "field 'to_role' must be a Role")
        if not isinstance(handoff.stage, Stage):
            _fail(hwhere, "field 'stage' must be a Stage")
        if not _is_int(handoff.seq) or handoff.seq < 1:
            _fail(hwhere, "field 'seq' must be an int >= 1")
    _check_str_list(state.qa_notes, where, "qa_notes")
    if state.qa_passed is not None and not isinstance(state.qa_passed, bool):
        _fail(where, "field 'qa_passed' must be None or a bool")
    _check_str_list(state.errors, where, "errors")
    if state.outcome is not None and not isinstance(state.outcome, Outcome):
        _fail(where, f"field 'outcome' must be an Outcome, got {state.outcome!r}")

    # Stage gates.
    if state.stage in (Stage.REVIEW, Stage.QA):
        if not state.research_notes:
            _fail(where, f"stage '{state.stage.value}' requires research_notes "
                         "(research must have happened before review)")
        if not state.code:
            _fail(where, f"stage '{state.stage.value}' requires code "
                         "(nothing to review yet)")
    if state.stage == Stage.DONE:
        if state.verdict is not Verdict.APPROVE:
            _fail(where, "stage 'done' requires verdict approve")
        if state.outcome is not Outcome.APPROVED:
            _fail(where, "stage 'done' requires outcome approved")
    if state.stage == Stage.ESCALATED:
        if state.outcome is not Outcome.ESCALATED:
            _fail(where, "stage 'escalated' requires outcome escalated")
        if not state.errors:
            _fail(where, "stage 'escalated' requires at least one recorded error")
    if state.qa_notes and state.qa_passed is None:
        _fail(where, "qa_notes present but qa_passed is undecided (None)")
    return state


def new_task(task: str, task_id: str) -> SwarmState:
    """Create a fresh, validated initial state for a task."""
    return validate_state(SwarmState(task_id=task_id, task=task),
                          where="new_task")


def evolve(state: SwarmState, **changes: Any) -> SwarmState:
    """Return a new validated state with ``changes`` applied.

    The only way agents should produce a new state. List/dict values are
    deep-copied so the old state is never mutated through a shared
    reference. Raises :class:`StateValidationError` if the result fails
    the schema - including when the input state itself is already bad.
    """
    validate_state(state, where="evolve input")
    safe = copy.deepcopy(changes)
    try:
        new = replace(state, **safe)
    except TypeError as exc:  # unknown field name
        raise StateValidationError(f"evolve: {exc}") from exc
    return validate_state(new, where="evolve output")


# ---------------------------------------------------------------------------
# Serialisation (dict <-> state, strict: unknown/missing/wrong-typed fields
# are rejected, so a state read back from JSON is checked, not trusted).
# ---------------------------------------------------------------------------

_STATE_FIELDS = {
    "task_id": str,
    "task": str,
    "stage": Stage,
    "research_notes": list,
    "design_notes": list,
    "code": (str, type(None)),
    "review_votes": list,
    "verdict": (Verdict, type(None)),
    "correction_round": int,
    "attempts": dict,
    "handoffs": list,
    "qa_notes": list,
    "qa_passed": (bool, type(None)),
    "errors": list,
    "outcome": (Outcome, type(None)),
}


def state_to_dict(state: SwarmState) -> dict[str, Any]:
    """Serialise a validated state to plain JSON-friendly data."""
    validate_state(state, where="state_to_dict")
    return {
        "task_id": state.task_id,
        "task": state.task,
        "stage": state.stage.value,
        "research_notes": list(state.research_notes),
        "design_notes": list(state.design_notes),
        "code": state.code,
        "review_votes": [
            {"voter": v.voter, "verdict": v.verdict.value,
             "reason": v.reason, "round": v.round}
            for v in state.review_votes
        ],
        "verdict": state.verdict.value if state.verdict else None,
        "correction_round": state.correction_round,
        "attempts": dict(state.attempts),
        "handoffs": [
            {"from_role": h.from_role.value, "to_role": h.to_role.value,
             "stage": h.stage.value, "seq": h.seq}
            for h in state.handoffs
        ],
        "qa_notes": list(state.qa_notes),
        "qa_passed": state.qa_passed,
        "errors": list(state.errors),
        "outcome": state.outcome.value if state.outcome else None,
    }


def state_from_dict(data: Any) -> SwarmState:
    """Rebuild a state from a dict, rejecting anything malformed.

    Missing required fields, unknown fields, and wrong-typed values all
    raise :class:`StateValidationError`. ``stage`` / ``verdict`` /
    ``outcome`` are given as their string values.
    """
    where = "state_from_dict"
    if not isinstance(data, dict):
        _fail(where, f"expected dict, got {type(data).__name__}")
    unknown = set(data) - set(_STATE_FIELDS)
    if unknown:
        _fail(where, f"unknown field(s): {sorted(unknown)}")
    for required in ("task_id", "task"):
        if required not in data:
            _fail(where, f"missing required field '{required}'")

    def enum_value(enum_cls: type[Enum], value: Any, name: str) -> Enum:
        if not isinstance(value, str):
            _fail(where, f"field '{name}' must be a string enum value")
        try:
            return enum_cls(value)
        except ValueError:
            _fail(where, f"field '{name}' has unknown value {value!r}")

    votes: list[Vote] = []
    for i, raw in enumerate(data.get("review_votes", [])):
        vwhere = f"{where}.review_votes[{i}]"
        if not isinstance(raw, dict):
            _fail(vwhere, "vote must be a dict")
        if set(raw) != {"voter", "verdict", "reason", "round"}:
            _fail(vwhere, "vote must have exactly voter/verdict/reason/round")
        votes.append(Vote(
            voter=raw["voter"],
            verdict=enum_value(Verdict, raw["verdict"], "verdict"),
            reason=raw["reason"],
            round=raw["round"],
        ))
    handoffs: list[Handoff] = []
    for i, raw in enumerate(data.get("handoffs", [])):
        hwhere = f"{where}.handoffs[{i}]"
        if not isinstance(raw, dict):
            _fail(hwhere, "handoff must be a dict")
        if set(raw) != {"from_role", "to_role", "stage", "seq"}:
            _fail(hwhere, "handoff must have exactly "
                          "from_role/to_role/stage/seq")
        handoffs.append(Handoff(
            from_role=enum_value(Role, raw["from_role"], "from_role"),
            to_role=enum_value(Role, raw["to_role"], "to_role"),
            stage=enum_value(Stage, raw["stage"], "stage"),
            seq=raw["seq"],
        ))

    state = SwarmState(
        task_id=data["task_id"],
        task=data["task"],
        stage=enum_value(Stage, data["stage"], "stage")
        if "stage" in data else Stage.RESEARCH,
        research_notes=data.get("research_notes", []),
        design_notes=data.get("design_notes", []),
        code=data.get("code"),
        review_votes=votes,
        verdict=enum_value(Verdict, data["verdict"], "verdict")
        if data.get("verdict") is not None else None,
        correction_round=data.get("correction_round", 0),
        attempts=data.get("attempts", {}),
        handoffs=handoffs,
        qa_notes=data.get("qa_notes", []),
        qa_passed=data.get("qa_passed"),
        errors=data.get("errors", []),
        outcome=enum_value(Outcome, data["outcome"], "outcome")
        if data.get("outcome") is not None else None,
    )
    return validate_state(state, where=where)
