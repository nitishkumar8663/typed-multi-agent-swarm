"""Demo: the typed swarm, proved with observed evidence.

Task: "Write a small Python function `is_prime(n)` and review it."

Three scenes, all with deterministic stub agents (no model needed):

1. Happy path - Researcher -> Coder -> two approving Reviewers -> QA.
   The typed state is validated at every handoff by the supervisor.
2. Disagreement - the two reviewers split 1-1. The supervisor's
   tie-break (default: request changes) sends the code back to the
   coder; round 2 both approve. Every vote is recorded.
3. Malformed handoff - the first coder hands back `code=123` (an int,
   breaking the schema). The supervisor rejects the handoff, retries
   with the replacement coder, and the run still completes.

Run from the project root:  python demo/swarm_demo.py
Writes the transcript to demo/evidence.txt.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swarm import (  # noqa: E402
    DeterministicCoder,
    DeterministicQA,
    DeterministicResearcher,
    DeterministicReviewer,
    MalformedAgent,
    Outcome,
    Role,
    Supervisor,
    Verdict,
    validate_state,
)

EVIDENCE = Path(__file__).resolve().parent / "evidence.txt"

IS_PRIME_V1 = '''def is_prime(n: int) -> bool:
    """Return True if n is prime."""
    if n < 2:
        return False
    for i in range(2, int(n ** 0.5) + 1):
        if n % i == 0:
            return False
    return True
'''

IS_PRIME_V2 = '''def is_prime(n: int) -> bool:
    """Return True if n is a prime number (n >= 2 with no divisors)."""
    if not isinstance(n, int) or isinstance(n, bool):
        raise TypeError("is_prime expects an int")
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0:
        return False
    for i in range(3, int(n ** 0.5) + 1, 2):
        if n % i == 0:
            return False
    return True
'''


class Tee:
    """Print to stdout and append to the evidence file."""

    def __init__(self, path: Path):
        self.path = path
        self.path.write_text("")

    def __call__(self, line: str = "") -> None:
        print(line)
        with self.path.open("a") as fh:
            fh.write(line + "\n")


def show_state(out, label: str, result) -> None:
    state = result.state
    validate_state(state, where=label)  # independent re-validation
    out(f"  [{label}] state validates OK")
    out(f"    stage={state.stage.value} verdict={state.verdict.value if state.verdict else None} "
        f"outcome={state.outcome.value if state.outcome else None}")
    out(f"    research_notes={len(state.research_notes)} "
        f"code_lines={len(state.code.splitlines()) if state.code else 0} "
        f"votes={len(state.review_votes)} handoffs={len(state.handoffs)} "
        f"attempts={state.attempts}")
    for vote in state.review_votes:
        out(f"    vote: {vote.voter} -> {vote.verdict.value} "
            f"(round {vote.round}) - {vote.reason}")
    out(f"    audit events: {len(result.events)}")


def scene_1(out) -> None:
    out("SCENE 1 - happy path: researcher -> coder -> 2 reviewers -> QA")
    out("  task: Write a small Python function `is_prime(n)` and review it.")
    agents = {
        Role.RESEARCHER: [DeterministicResearcher(
            "researcher-qwen3.8",
            ["trial division up to sqrt(n) is the standard simple check",
             "edge cases: n < 2 is not prime; 2 is prime"])],
        Role.CODER: [DeterministicCoder("coder-qwen3-coder", IS_PRIME_V1)],
        Role.REVIEWER: [
            DeterministicReviewer("reviewer-glimmer-1", Verdict.APPROVE,
                                  "correct; handles n < 2"),
            DeterministicReviewer("reviewer-glimmer-2", Verdict.APPROVE,
                                  "clean; no secrets, no scope creep"),
        ],
        Role.QA: [DeterministicQA("qa-qwen3.8", passed=True,
                                  note="is_prime(2)=True, is_prime(4)=False, "
                                  "is_prime(17)=True - all pass")],
    }
    result = Supervisor(agents).run(
        "Write a small Python function `is_prime(n)` and review it.",
        task_id="demo-scene-1")
    assert result.ok and result.outcome is Outcome.APPROVED
    for ev in result.events:
        out(f"  #{ev.seq:02d} [{ev.kind}] {ev.detail}")
    show_state(out, "scene-1 final", result)
    out("  => APPROVED, ready for Nitish (final human gate)")
    out()


def scene_2(out) -> None:
    out("SCENE 2 - disagreement: reviewers split 1-1, supervisor tie-breaks")
    agents = {
        Role.RESEARCHER: [DeterministicResearcher(
            "researcher-qwen3.8",
            ["trial division up to sqrt(n); bool is an int subclass in "
             "Python - guard against is_prime(True)"])],
        Role.CODER: [DeterministicCoder("coder-qwen3-coder", IS_PRIME_V1,
                                        revised_code=IS_PRIME_V2)],
        Role.REVIEWER: [
            DeterministicReviewer("reviewer-glimmer-1", Verdict.APPROVE,
                                  "correct for ints"),
            # Same reviewer, different stance each round: round 1 it
            # requests changes, round 2 (after the fix) it approves.
            _RoundAwareReviewer("reviewer-glimmer-2"),
        ],
        Role.QA: [DeterministicQA("qa-qwen3.8", passed=True,
                                  note="is_prime(True) now raises TypeError")],
    }
    result = Supervisor(agents).run(
        "Write a small Python function `is_prime(n)` and review it.",
        task_id="demo-scene-2")
    assert result.ok and result.outcome is Outcome.APPROVED
    for ev in result.events:
        out(f"  #{ev.seq:02d} [{ev.kind}] {ev.detail}")
    show_state(out, "scene-2 final", result)
    out(f"  code shipped is the revised version: "
        f"{'raise TypeError' in (result.state.code or '')}")
    out("  => round 1 tie broken by supervisor (request changes); "
        "round 2 unanimous approve")
    out()


class _RoundAwareReviewer:
    """Demo reviewer: requests changes in round 1 (bool-input hole),
    approves in round 2 once the coder fixed it."""

    role = Role.REVIEWER

    def __init__(self, name: str):
        self.name = name

    def __call__(self, state):
        from swarm import Verdict as _V, Vote as _Vote, evolve as _evolve
        if state.correction_round == 0:
            verdict, reason = _V.REQUEST_CHANGES, "is_prime(True) returns True - bool is an int"
        else:
            verdict, reason = _V.APPROVE, "bool guard added; correct"
        vote = _Vote(voter=self.name, verdict=verdict, reason=reason,
                     round=state.correction_round + 1)
        return _evolve(state, review_votes=[*state.review_votes, vote])


def scene_3(out) -> None:
    out("SCENE 3 - malformed handoff: first coder returns code=123 (int)")
    out("  The schema says code must be a string or None. Watch the "
        "supervisor reject it and use the replacement coder.")
    agents = {
        Role.RESEARCHER: [DeterministicResearcher(
            "researcher-qwen3.8", ["trial division up to sqrt(n)"])],
        Role.CODER: [MalformedAgent(Role.CODER, "coder-broken"),
                     DeterministicCoder("coder-qwen3-coder", IS_PRIME_V1)],
        Role.REVIEWER: [
            DeterministicReviewer("reviewer-glimmer-1", Verdict.APPROVE,
                                  "correct"),
        ],
        Role.QA: [DeterministicQA("qa-qwen3.8", passed=True, note="checks pass")],
    }
    result = Supervisor(agents).run(
        "Write a small Python function `is_prime(n)` and review it.",
        task_id="demo-scene-3")
    assert result.ok and result.outcome is Outcome.APPROVED
    for ev in result.events:
        out(f"  #{ev.seq:02d} [{ev.kind}] {ev.detail}")
    out(f"  recorded errors on the final state: {result.state.errors}")
    show_state(out, "scene-3 final", result)
    out("  => malformed handoff rejected (never reached the reviewer); "
        "replacement coder completed the run")
    out()


def main() -> None:
    out = Tee(EVIDENCE)
    out("Typed Multi-Agent Swarm - demo evidence")
    out("Task in all scenes: write and review `is_prime(n)`.")
    out("Agents are deterministic stubs; no model is called.")
    out()
    scene_1(out)
    scene_2(out)
    scene_3(out)
    out("All three scenes completed as asserted. "
        "Transcript saved to demo/evidence.txt")


if __name__ == "__main__":
    main()
