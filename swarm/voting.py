"""Consensus voting: how the swarm decides when reviewers disagree.

Rules (mirror the real team: reviewer.md caps correction at 3 rounds,
then escalates to the coordinator):

- Majority wins: more APPROVE than REQUEST_CHANGES approves, and vice
  versa.
- Tie: the supervisor breaks it with its configured ``tie_breaker``
  verdict (default REQUEST_CHANGES - the conservative, bad-cop default:
  a split review does not ship). The tie-break is recorded, not silent.
- No tie-breaker configured: a tie escalates (verdict ESCALATE).
- Every vote is recorded on the state (``review_votes``) and in the
  tally result, so a decision can always be audited back to who voted
  what, in which round.
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import QuorumError
from .state import Verdict, Vote


@dataclass(frozen=True)
class Tally:
    """The result of tallying one round of review votes."""

    verdict: Verdict
    approve: int
    request_changes: int
    tie: bool
    tie_broken_by: str | None  # "supervisor" when the tie-breaker decided
    votes: tuple[Vote, ...]  # the votes counted, in voter order


def tally_votes(votes: list[Vote], *, round: int | None = None,
                tie_breaker: Verdict | None = None) -> Tally:
    """Tally review votes for one round.

    ``round`` filters to that correction round (default: all votes given,
    which callers should only do when a run has had exactly one round).
    ``tie_breaker`` is the supervisor's deciding verdict on a tie; pass
    None and a tie escalates instead.
    """
    counted = [v for v in votes if round is None or v.round == round]
    if not counted:
        raise QuorumError("no votes to tally"
                          + (f" for round {round}" if round else ""))
    approve = sum(1 for v in counted if v.verdict is Verdict.APPROVE)
    changes = sum(1 for v in counted
                  if v.verdict is Verdict.REQUEST_CHANGES)
    if approve > changes:
        verdict, tie, broken_by = Verdict.APPROVE, False, None
    elif changes > approve:
        verdict, tie, broken_by = Verdict.REQUEST_CHANGES, False, None
    elif tie_breaker is not None:
        verdict, tie, broken_by = tie_breaker, True, "supervisor"
    else:
        verdict, tie, broken_by = Verdict.ESCALATE, True, None
    return Tally(verdict=verdict, approve=approve, request_changes=changes,
                 tie=tie, tie_broken_by=broken_by,
                 votes=tuple(counted))
