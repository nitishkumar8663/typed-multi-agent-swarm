"""Agent roles: the fixed input/output contract every agent obeys.

An agent is any callable ``agent(state) -> state`` with ``role`` and
``name`` attributes. It receives a validated :class:`SwarmState`, fills
in *its own* fields, and returns a new state via :func:`evolve`. It must
not change ``stage`` / ``verdict`` / ``outcome`` and must not mutate its
input. The supervisor enforces both and treats a violation as an agent
failure (retry / replace / escalate).

Agents are swappable by construction: the supervisor takes a pool of
agents per role, so a deterministic stub (tests, demo) and a real
local-model call (production) are interchangeable. This module ships the
deterministic stubs plus:

- :class:`FlakyAgent` wraps another agent and fails N times first, for
  failure-handling tests and demos.
- :class:`MalformedAgent` hands back a state that breaks the schema,
  to prove the supervisor rejects it.
- :class:`ModelBackedAgent` wraps a caller-supplied ``call_fn`` (e.g.
  the Ollama client in :mod:`swarm.ollama`) so a real local model can
  fill a role without changing the supervisor or the tests.
"""

from __future__ import annotations

from typing import Callable, Protocol

from .errors import AgentFailedError
from .state import (
    ROLE_MODELS,
    Role,
    Stage,
    SwarmState,
    Verdict,
    Vote,
    evolve,
    validate_state,
)


class Agent(Protocol):
    """The agent contract: a role, a name, and one call."""

    role: Role
    name: str

    def __call__(self, state: SwarmState) -> SwarmState: ...


# ---------------------------------------------------------------------------
# Deterministic stub agents (tests and demo, no model needed)
# ---------------------------------------------------------------------------

class DeterministicResearcher:
    """Researcher stub: appends fixed notes. Models the team researcher
    (qwen3.8): survey first, then hand to the coder."""

    role = Role.RESEARCHER

    def __init__(self, name: str, notes: list[str]):
        self.name = name
        self.notes = list(notes)

    def __call__(self, state: SwarmState) -> SwarmState:
        return evolve(state,
                      research_notes=[*state.research_notes, *self.notes])


class DeterministicCoder:
    """Coder stub: writes fixed code (or revised code on later rounds).
    Models the team coder (qwen3-coder:30b): diff-first, tests included."""

    role = Role.CODER

    def __init__(self, name: str, code: str,
                 revised_code: str | None = None):
        self.name = name
        self.code = code
        self.revised_code = revised_code if revised_code is not None else code

    def __call__(self, state: SwarmState) -> SwarmState:
        code = self.revised_code if state.correction_round else self.code
        return evolve(state, code=code)


class DeterministicReviewer:
    """Reviewer stub: casts one fixed vote per call, in the current round.
    Models the team reviewer (muse-glimmer, bad cop): read-only, findings
    only, never its own code. Does not advance the stage: voting happens
    inside the REVIEW stage and the supervisor tallies."""

    role = Role.REVIEWER

    def __init__(self, name: str, verdict: Verdict, reason: str = ""):
        self.name = name
        self.verdict = verdict
        self.reason = reason

    def __call__(self, state: SwarmState) -> SwarmState:
        vote = Vote(voter=self.name, verdict=self.verdict,
                    reason=self.reason, round=state.correction_round + 1)
        return evolve(state, review_votes=[*state.review_votes, vote])


class DeterministicQA:
    """QA stub: records a pass/fail verdict with notes. Models the team QA
    (qwen3.8 + deterministic test runner): test log + pass/fail, no
    improvement claims without a test result."""

    role = Role.QA

    def __init__(self, name: str, passed: bool = True, note: str = ""):
        self.name = name
        self.passed = passed
        self.note = note

    def __call__(self, state: SwarmState) -> SwarmState:
        notes = [*state.qa_notes, self.note] if self.note else state.qa_notes
        return evolve(state, qa_notes=notes, qa_passed=self.passed)


class DeterministicDesigner:
    """Designer stub: appends design notes. Models the team designer
    (Material 3 design law; screenshot review, no business logic)."""

    role = Role.DESIGNER

    def __init__(self, name: str, notes: list[str]):
        self.name = name
        self.notes = list(notes)

    def __call__(self, state: SwarmState) -> SwarmState:
        return evolve(state,
                      design_notes=[*state.design_notes, *self.notes])


# ---------------------------------------------------------------------------
# Failure-injection agents (tests + demo)
# ---------------------------------------------------------------------------

class FlakyAgent:
    """Wraps an agent and raises :class:`AgentFailedError` ``fail_times``
    times before delegating. Proves retry-then-succeed."""

    def __init__(self, wrapped: Agent, fail_times: int = 1,
                 error: str = "simulated transient failure"):
        self.wrapped = wrapped
        self.role = wrapped.role
        self.name = f"{wrapped.name} (flaky x{fail_times})"
        self.fail_times = fail_times
        self.error = error
        self.failures = 0

    def __call__(self, state: SwarmState) -> SwarmState:
        if self.failures < self.fail_times:
            self.failures += 1
            raise AgentFailedError(f"{self.wrapped.name}: {self.error} "
                                   f"(failure {self.failures}/"
                                   f"{self.fail_times})")
        return self.wrapped(state)


class AlwaysFailingAgent:
    """Always raises. Proves replace-with-next-agent and escalation."""

    def __init__(self, role: Role, name: str,
                 error: str = "simulated permanent failure"):
        self.role = role
        self.name = name
        self.error = error

    def __call__(self, state: SwarmState) -> SwarmState:
        raise AgentFailedError(f"{self.name}: {self.error}")


class MalformedAgent:
    """Hands back a state that breaks the schema (``code`` set to an int,
    bypassing the frozen dataclass) to prove the supervisor rejects a
    malformed handoff instead of passing it on."""

    def __init__(self, role: Role, name: str):
        self.role = role
        self.name = name

    def __call__(self, state: SwarmState) -> SwarmState:
        bad = evolve(state, code="x = 1\n")
        object.__setattr__(bad, "code", 123)  # violates the schema
        return bad


class StageBreakingAgent:
    """Hands back a state with the stage changed, which the agent contract
    forbids (the supervisor owns transitions). Proves the supervisor
    rejects it as a failure."""

    def __init__(self, role: Role, name: str):
        self.role = role
        self.name = name

    def __call__(self, state: SwarmState) -> SwarmState:
        # A fresh copy (never mutate the input), then break the stage
        # past validation so the supervisor's own stage check catches it.
        bad = evolve(state)
        object.__setattr__(bad, "stage", Stage.CODE)
        return bad


# ---------------------------------------------------------------------------
# Model-backed agent (production wiring, unused by tests/demo)
# ---------------------------------------------------------------------------

class ModelBackedAgent:
    """An agent whose output comes from a local model.

    ``call_fn`` is ``call_fn(prompt, state) -> str``: the raw model
    reply. ``apply_fn`` is ``apply_fn(reply, state) -> state``: how that
    reply maps onto the agent's own fields (parsing is role-specific and
    belongs to the caller, not the library). Both are injected, so tests
    can pass a fake ``call_fn`` and production can pass the Ollama client
    from :mod:`swarm.ollama` with no other change.
    """

    def __init__(self, role: Role, name: str,
                 call_fn: Callable[[str, SwarmState], str],
                 apply_fn: Callable[[str, SwarmState], SwarmState]):
        self.role = role
        self.name = name
        self.call_fn = call_fn
        self.apply_fn = apply_fn

    def __call__(self, state: SwarmState) -> SwarmState:
        prompt = (f"Role: {self.role.value}. Task: {state.task}\n"
                  f"Research notes: {state.research_notes}\n"
                  f"Code so far: {state.code or '(none)'}\n"
                  f"Correction round: {state.correction_round}")
        # Feedback for correction rounds: the latest review votes and QA
        # notes, so a revising agent knows WHAT to fix. Votes are
        # recorded with round == correction_round + 1 at review time, and
        # the supervisor bumps correction_round before looping back, so
        # the latest round is state.correction_round. Without this the
        # coder re-runs blind on every correction round.
        latest_votes = [v for v in state.review_votes
                        if v.round == state.correction_round]
        if latest_votes:
            lines = [
                f"- {v.voter}: {v.verdict.value}"
                + (f": {v.reason}" if v.reason else "")
                for v in latest_votes
            ]
            prompt += "\nLatest review votes:\n" + "\n".join(lines)
        if state.qa_notes:
            prompt += ("\nQA notes:\n"
                       + "\n".join(f"- {n}" for n in state.qa_notes))
        reply = self.call_fn(prompt, state)
        result = self.apply_fn(reply, state)
        return validate_state(result, where=f"handoff from {self.name}")


__all__ = [
    "Agent",
    "AlwaysFailingAgent",
    "DeterministicCoder",
    "DeterministicDesigner",
    "DeterministicQA",
    "DeterministicResearcher",
    "DeterministicReviewer",
    "FlakyAgent",
    "MalformedAgent",
    "ModelBackedAgent",
    "ROLE_MODELS",
    "StageBreakingAgent",
]
