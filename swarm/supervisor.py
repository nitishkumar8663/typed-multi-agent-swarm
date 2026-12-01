"""Supervisor orchestration: route tasks through the topology, enforce the
typed state at every handoff, and handle agent failure.

The topology mirrors the real Spark team (team/team-workflow.md):
coordinator splits the task -> researcher -> coder -> reviewer (votes) ->
QA -> coordinator gates delivery to Nitish. The supervisor *is* the
coordinator for a run; Nitish remains the final human gate outside it.

Failure policy (nothing is ever silently dropped):

- An agent that raises, returns an invalid state, changes the stage
  (forbidden - the supervisor owns transitions), or returns without
  doing its job is a failed attempt. The supervisor retries it up to
  ``max_attempts``, then tries the next agent in the role's pool.
- If a whole pool is exhausted, the run **escalates**: stage ESCALATED,
  outcome ESCALATED, the reason recorded in ``state.errors`` and in the
  audit trail, and a :class:`RunResult` is returned. The caller sees the
  escalation; nothing vanishes.
- Reviewers that fail are skipped (recorded) as long as quorum
  (``min_reviewers`` votes) is still met; below quorum the run escalates.
- A REQUEST_CHANGES verdict - from review, or from a QA failure - loops
  back to the CODER, up to ``max_correction_rounds`` (3, matching the
  real team's reviewer rule), then escalates.

Every handoff, vote, retry, replacement and escalation is recorded in
``RunResult.events`` in order, so a run is fully auditable.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from .agents import Agent
from .errors import AgentFailedError, StateValidationError
from .state import (
    Handoff,
    Outcome,
    Role,
    Stage,
    SwarmState,
    Verdict,
    evolve,
    new_task,
    validate_state,
)
from .voting import tally_votes

#: The default topology: research -> code -> review -> QA.
DEFAULT_TOPOLOGY: tuple[Stage, ...] = (
    Stage.RESEARCH,
    Stage.CODE,
    Stage.REVIEW,
    Stage.QA,
)

#: Which role works each stage.
STAGE_ROLE: dict[Stage, Role] = {
    Stage.RESEARCH: Role.RESEARCHER,
    Stage.CODE: Role.CODER,
    Stage.REVIEW: Role.REVIEWER,
    Stage.QA: Role.QA,
    Stage.DESIGN: Role.DESIGNER,
}

#: Stages a topology may contain (DONE / ESCALATED are outcomes, not work).
WORK_STAGES = frozenset(STAGE_ROLE)


@dataclass(frozen=True)
class RunEvent:
    """One audit-trail entry, in run order."""

    seq: int
    kind: str  # run_started | handoff | vote | tally | retry | replace |
    #            skipped | correction | escalate | run_finished
    detail: str
    role: Role | None = None


@dataclass(frozen=True)
class RunResult:
    """The outcome of a supervised run: final state, outcome, audit trail."""

    state: SwarmState
    outcome: Outcome
    events: tuple[RunEvent, ...]

    @property
    def ok(self) -> bool:
        """True when the run was approved (ready for Nitish's final gate)."""
        return self.outcome is Outcome.APPROVED


class _Escalate(Exception):
    """Internal: the run must escalate with this reason."""


class Supervisor:
    """Routes tasks through a topology of agent pools.

    ``agents`` maps each :class:`Role` to a list of agents (the pool).
    The first agent is tried first; on failure the supervisor retries it,
    then moves to the next agent in the pool.
    """

    def __init__(self, agents: dict[Role, list[Agent]], *,
                 topology: tuple[Stage, ...] = DEFAULT_TOPOLOGY,
                 max_attempts: int = 2,
                 max_correction_rounds: int = 3,
                 tie_breaker: Verdict | None = Verdict.REQUEST_CHANGES,
                 min_reviewers: int = 1):
        if not topology:
            raise ValueError("topology must list at least one stage")
        if len(set(topology)) != len(topology):
            raise ValueError(f"topology must not repeat a stage: {topology}")
        for stage in topology:
            if stage not in WORK_STAGES:
                raise ValueError(f"topology stage {stage!r} is not a work "
                                 f"stage (DONE/ESCALATED are outcomes)")
        # The schema requires research before review/QA, so the topology
        # must put RESEARCH before either of them - otherwise the run
        # could never pass the stage gate. Fail fast, at construction.
        for gated in (Stage.REVIEW, Stage.QA):
            if gated in topology and Stage.RESEARCH not in topology:
                raise ValueError(
                    f"topology with stage '{gated.value}' needs RESEARCH "
                    f"before it (the schema requires research notes)")
            if (gated in topology and
                    topology.index(Stage.RESEARCH) > topology.index(gated)):
                raise ValueError(
                    f"topology stage '{gated.value}' comes before RESEARCH "
                    f"(the schema requires research notes first)")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if max_correction_rounds < 0:
            raise ValueError("max_correction_rounds must be >= 0")
        if min_reviewers < 1:
            raise ValueError("min_reviewers must be >= 1")
        self.topology = tuple(topology)
        self.agents = {role: list(pool) for role, pool in agents.items()}
        for stage in self.topology:
            role = STAGE_ROLE[stage]
            if not self.agents.get(role):
                raise ValueError(f"topology needs stage "
                                 f"'{stage.value}' but no {role.value} "
                                 f"agent is registered")
        self.max_attempts = max_attempts
        self.max_correction_rounds = max_correction_rounds
        self.tie_breaker = tie_breaker
        self.min_reviewers = min_reviewers

    # -- public API ----------------------------------------------------

    def run(self, task: str, task_id: str | None = None) -> RunResult:
        """Run one task through the topology. Never raises for agent
        failure - failure ends the run as an ESCALATED RunResult."""
        task_id = task_id or f"swarm-{uuid.uuid4().hex[:8]}"
        state = new_task(task, task_id)
        events: list[RunEvent] = []
        seq = [0]

        def event(kind: str, detail: str,
                  role: Role | None = None) -> None:
            seq[0] += 1
            events.append(RunEvent(seq[0], kind, detail, role))

        event("run_started", f"task {task_id!r}: {task}", Role.SUPERVISOR)
        try:
            idx = 0
            while idx < len(self.topology):
                stage = self.topology[idx]
                state = evolve(state, stage=stage)
                if stage is Stage.REVIEW:
                    action, state = self._run_review(state, idx, event)
                    if action == "advance":
                        idx += 1
                        continue
                    code_idx = self._code_index()
                    if code_idx < 0:
                        raise _Escalate("review requested changes but the "
                                        "topology has no CODE stage to "
                                        "revise in")
                    idx = code_idx
                    continue
                state = self._run_stage(state, stage, idx, event)
                if stage is Stage.QA and state.qa_passed is False:
                    if state.correction_round < self.max_correction_rounds:
                        state = evolve(
                            state, verdict=Verdict.REQUEST_CHANGES,
                            correction_round=state.correction_round + 1)
                        event("correction",
                              f"QA failed; correction round "
                              f"{state.correction_round}; back to coder",
                              Role.SUPERVISOR)
                        code_idx = self._code_index()
                        if code_idx < 0:
                            raise _Escalate("QA failed but the topology "
                                            "has no CODE stage to revise in")
                        idx = code_idx
                        continue
                    raise _Escalate(
                        f"QA still failing after "
                        f"{self.max_correction_rounds} correction round(s)")
                idx += 1
        except _Escalate as esc:
            return self._escalate(state, str(esc), events, event)
        state = evolve(state, stage=Stage.DONE, verdict=Verdict.APPROVE,
                       outcome=Outcome.APPROVED)
        event("run_finished", "approved - ready for Nitish (final human "
                              "gate)", Role.SUPERVISOR)
        return RunResult(state=state, outcome=Outcome.APPROVED,
                         events=tuple(events))

    # -- internals -----------------------------------------------------

    def _code_index(self) -> int:
        return self.topology.index(Stage.CODE) if Stage.CODE in self.topology else -1

    def _next_role(self, idx: int) -> Role:
        if idx + 1 < len(self.topology):
            return STAGE_ROLE[self.topology[idx + 1]]
        return Role.SUPERVISOR

    def _bump_attempt(self, state: SwarmState, role: Role) -> SwarmState:
        attempts = dict(state.attempts)
        attempts[role.value] = attempts.get(role.value, 0) + 1
        return evolve(state, attempts=attempts)

    def _record_error(self, state: SwarmState, message: str) -> SwarmState:
        return evolve(state, errors=[*state.errors, message])

    def _record_handoff(self, state: SwarmState, from_role: Role,
                        to_role: Role, stage: Stage) -> SwarmState:
        handoff = Handoff(from_role=from_role, to_role=to_role,
                          stage=stage, seq=len(state.handoffs) + 1)
        return evolve(state, handoffs=[*state.handoffs, handoff])

    def _stage_output_ok(self, stage: Stage, state: SwarmState) -> bool:
        """Did the agent actually do its stage's job?"""
        if stage is Stage.RESEARCH:
            return bool(state.research_notes)
        if stage is Stage.CODE:
            return bool(state.code)
        if stage is Stage.QA:
            return state.qa_passed is not None
        if stage is Stage.DESIGN:
            return bool(state.design_notes)
        return True

    def _run_stage(self, state: SwarmState, stage: Stage, idx: int,
                   event) -> SwarmState:
        """Run one non-review stage with retry/replace. Returns the new
        state on success; raises _Escalate when the pool is exhausted."""
        role = STAGE_ROLE[stage]
        last_error = "no agent tried (unreachable)"
        pool = self.agents[role]
        for i, agent in enumerate(pool):
            for attempt in range(1, self.max_attempts + 1):
                state = self._bump_attempt(state, role)
                try:
                    result = agent(state)
                except (AgentFailedError, StateValidationError) as exc:
                    last_error = str(exc)
                except Exception as exc:  # an agent crash is a failure, not a run crash
                    last_error = f"{agent.name} crashed: {exc!r}"
                else:
                    failure = self._check_handoff(state, result, stage)
                    if failure is None:
                        event("handoff",
                              f"{agent.name} -> {self._next_role(idx).value} "
                              f"(stage {stage.value}, attempt {attempt})",
                              role)
                        return self._record_handoff(
                            result, role, self._next_role(idx), stage)
                    last_error = failure
                state = self._record_error(state, last_error)
                event("retry", f"{agent.name} failed at stage "
                               f"{stage.value} (attempt {attempt}/"
                               f"{self.max_attempts}): {last_error}", role)
            if i + 1 < len(pool):
                event("replace", f"{agent.name} exhausted "
                                 f"({self.max_attempts} attempt(s)); trying "
                                 f"next {role.value} agent: {pool[i + 1].name}",
                      role)
        raise _Escalate(f"stage '{stage.value}': all {role.value} agents "
                        f"exhausted; last error: {last_error}")

    def _check_handoff(self, before: SwarmState, result: SwarmState,
                       stage: Stage) -> str | None:
        """Validate an agent's returned state. None = acceptable."""
        try:
            validate_state(result, where=f"handoff from stage {stage.value}")
        except StateValidationError as exc:
            return f"malformed handoff rejected: {exc}"
        if result.stage is not stage:
            return (f"contract violation: agent changed stage "
                    f"'{before.stage.value}' -> '{result.stage.value}' "
                    f"(supervisor owns transitions)")
        if not self._stage_output_ok(stage, result):
            return (f"agent returned without doing its job at stage "
                    f"'{stage.value}'")
        return None

    def _run_review(self, state: SwarmState, idx: int, event
                    ) -> tuple[str, SwarmState]:
        """Collect votes from the reviewer pool and tally them.

        Returns ("advance", state) when the code is approved,
        ("back", state) when it goes back to the coder for a correction
        round. Raises _Escalate on quorum failure, tie-with-no-breaker,
        or exhausted correction rounds.
        """
        role = Role.REVIEWER
        current_round = state.correction_round + 1
        for reviewer in self.agents[role]:
            voted = False
            for attempt in range(1, self.max_attempts + 1):
                state = self._bump_attempt(state, role)
                votes_before = len(state.review_votes)
                try:
                    result = reviewer(state)
                except (AgentFailedError, StateValidationError) as exc:
                    last_error = str(exc)
                except Exception as exc:
                    last_error = f"{reviewer.name} crashed: {exc!r}"
                else:
                    try:
                        validate_state(result, where="handoff from reviewer")
                    except StateValidationError as exc:
                        last_error = f"malformed handoff rejected: {exc}"
                    else:
                        new_votes = result.review_votes[votes_before:]
                        if (result.stage is Stage.REVIEW and new_votes
                                and new_votes[-1].round == current_round):
                            vote = new_votes[-1]
                            event("vote",
                                  f"{vote.voter}: {vote.verdict.value} "
                                  f"(round {vote.round})"
                                  + (f" - {vote.reason}" if vote.reason
                                     else ""),
                                  role)
                            state = result
                            voted = True
                            break
                        last_error = ("reviewer returned no vote for round "
                                      f"{current_round}")
                state = self._record_error(state, last_error)
                event("retry", f"{reviewer.name} failed: {last_error}", role)
            if not voted:
                event("skipped", f"{reviewer.name} produced no vote after "
                                 f"{self.max_attempts} attempt(s); skipped",
                      role)
        votes = [v for v in state.review_votes if v.round == current_round]
        if len(votes) < self.min_reviewers:
            raise _Escalate(f"review: only {len(votes)} vote(s) in round "
                            f"{current_round}, need {self.min_reviewers} "
                            f"(quorum not met)")
        tally = tally_votes(votes, tie_breaker=self.tie_breaker)
        event("tally",
              f"round {current_round}: {tally.approve} approve / "
              f"{tally.request_changes} request-changes"
              + (" - tie, broken by supervisor: "
                 f"{tally.verdict.value}" if tally.tie and tally.tie_broken_by
                 else "")
              + (f" -> {tally.verdict.value}"),
              Role.SUPERVISOR)
        if tally.verdict is Verdict.APPROVE:
            state = evolve(state, verdict=Verdict.APPROVE)
            event("handoff",
                  f"reviewers -> {self._next_role(idx).value} "
                  f"(stage review, approved {tally.approve}-"
                  f"{tally.request_changes})", Role.REVIEWER)
            return "advance", self._record_handoff(
                state, Role.REVIEWER, self._next_role(idx), Stage.REVIEW)
        if tally.verdict is Verdict.REQUEST_CHANGES:
            if state.correction_round < self.max_correction_rounds:
                state = evolve(state, verdict=Verdict.REQUEST_CHANGES,
                               correction_round=state.correction_round + 1)
                event("correction",
                      f"review requested changes; correction round "
                      f"{state.correction_round}; back to coder",
                      Role.SUPERVISOR)
                event("handoff", "reviewers -> coder "
                                 "(stage review, changes requested)",
                      Role.REVIEWER)
                return "back", self._record_handoff(
                    state, Role.REVIEWER, Role.CODER, Stage.REVIEW)
            raise _Escalate(
                f"review: still requesting changes after "
                f"{self.max_correction_rounds} correction round(s)")
        raise _Escalate("review: tie with no supervisor tie-breaker")

    def _escalate(self, state: SwarmState, reason: str,
                  events: list[RunEvent], event) -> RunResult:
        """End the run as ESCALATED, with the reason recorded on the state
        and in the audit trail. Escalation is an outcome, never a drop."""
        state = evolve(state, stage=Stage.ESCALATED,
                       verdict=Verdict.ESCALATE,
                       outcome=Outcome.ESCALATED,
                       errors=[*state.errors, f"escalated: {reason}"])
        event("escalate", reason, Role.SUPERVISOR)
        return RunResult(state=state, outcome=Outcome.ESCALATED,
                         events=tuple(events))


__all__ = [
    "DEFAULT_TOPOLOGY",
    "RunEvent",
    "RunResult",
    "STAGE_ROLE",
    "Supervisor",
    "WORK_STAGES",
]
