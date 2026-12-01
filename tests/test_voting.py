"""Tests for swarm.voting: majority, ties, tie-breaks, recording."""
import unittest

from swarm.errors import QuorumError
from swarm.state import Verdict, Vote
from swarm.voting import tally_votes


def _votes(*verdicts, round=1):
    return [Vote(f"r{i + 1}", v, f"reason {i + 1}", round=round)
            for i, v in enumerate(verdicts)]


A = Verdict.APPROVE
C = Verdict.REQUEST_CHANGES


class TestMajority(unittest.TestCase):
    def test_majority_approve_wins(self):
        tally = tally_votes(_votes(A, A, C))
        self.assertEqual(tally.verdict, A)
        self.assertEqual((tally.approve, tally.request_changes), (2, 1))
        self.assertFalse(tally.tie)

    def test_majority_changes_wins(self):
        tally = tally_votes(_votes(A, C, C))
        self.assertEqual(tally.verdict, C)

    def test_unanimous_approve(self):
        tally = tally_votes(_votes(A, A))
        self.assertEqual(tally.verdict, A)
        self.assertFalse(tally.tie)

    def test_single_vote_decides(self):
        tally = tally_votes(_votes(C))
        self.assertEqual(tally.verdict, C)


class TestTies(unittest.TestCase):
    def test_tie_with_approve_breaker(self):
        tally = tally_votes(_votes(A, C), tie_breaker=A)
        self.assertTrue(tally.tie)
        self.assertEqual(tally.verdict, A)
        self.assertEqual(tally.tie_broken_by, "supervisor")

    def test_tie_with_changes_breaker(self):
        tally = tally_votes(_votes(A, C), tie_breaker=C)
        self.assertTrue(tally.tie)
        self.assertEqual(tally.verdict, C)
        self.assertEqual(tally.tie_broken_by, "supervisor")

    def test_tie_without_breaker_escalates(self):
        tally = tally_votes(_votes(A, C))
        self.assertTrue(tally.tie)
        self.assertEqual(tally.verdict, Verdict.ESCALATE)
        self.assertIsNone(tally.tie_broken_by)


class TestRecording(unittest.TestCase):
    def test_votes_recorded_in_tally(self):
        votes = _votes(A, C, A)
        tally = tally_votes(votes)
        self.assertEqual(list(tally.votes), votes)

    def test_round_filter_counts_only_that_round(self):
        votes = _votes(C, round=1) + _votes(A, A, round=2)
        tally = tally_votes(votes, round=2)
        self.assertEqual(tally.verdict, A)
        self.assertEqual((tally.approve, tally.request_changes), (2, 0))

    def test_no_votes_is_quorum_error(self):
        with self.assertRaises(QuorumError):
            tally_votes([])

    def test_no_votes_for_round_is_quorum_error(self):
        with self.assertRaises(QuorumError):
            tally_votes(_votes(A, round=1), round=2)


if __name__ == "__main__":
    unittest.main()
